"""GR00T N1.5 blue-v1 fine-tuning, without changing packages or controlling Sim.

Only embodiment 31's projector slices need optimizer states. Attention LoRA is
applied in memory; portable exports contain merged ordinary GR00T tensors.
Compact training checkpoints require this code and the pinned base model.
"""
import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from train_sim import (CAMERAS, HORIZON, FeatureType, PolicyFeature, GrootConfig,
                       GrootPolicy, SimData, make_groot_pre_post_processors)

BASE_REVISION = '869830fc749c35f34771aa5209f923ac57e4564e'


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


class ActiveCategoryLinear(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.register_buffer('W', original.W.detach())
        self.register_buffer('b', original.b.detach())
        self.active_W = nn.Parameter(original.W[31].detach().float().clone())
        self.active_b = nn.Parameter(original.b[31].detach().float().clone())

    def forward(self, x, cat_ids):
        if not torch.all(cat_ids == 31):
            raise ValueError('This training adapter supports only new_embodiment=31')
        # Same multiplication order as CategorySpecificLinear, without gradients
        # or Adam moments for the 31 unused embodiments.
        return torch.bmm(x, self.active_W[None].expand(x.shape[0], -1, -1)) + self.active_b[None, None]


class LoRALinear(nn.Module):
    def __init__(self, original, rank, alpha):
        super().__init__()
        self.base = original
        self.base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, original.in_features, device=original.weight.device))
        self.b = nn.Parameter(torch.zeros(original.out_features, rank, device=original.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank
        self.dropout = nn.Dropout(0.05)

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(self.dropout(x), self.a), self.b)


def replace_module(policy, name, replacement):
    parent, leaf = name.rsplit('.', 1)
    setattr(policy.get_submodule(parent), leaf, replacement)


def adapt(policy, rank):
    from lerobot.policies.groot.action_head.flow_matching_action_head import CategorySpecificLinear
    policy.requires_grad_(False)
    selected, loras = [], []
    for name, module in list(policy.named_modules()):
        if name.startswith('_groot_model.action_head.') and isinstance(module, CategorySpecificLinear):
            replace_module(policy, name, ActiveCategoryLinear(module))
            selected.append(name)
        elif (name.startswith(('_groot_model.action_head.model.', '_groot_model.action_head.vl_self_attention.'))
              and isinstance(module, nn.Linear)
              and name.endswith(('.to_q', '.to_k', '.to_v', '.to_out.0'))):
            replace_module(policy, name, LoRALinear(module, rank, rank))
            loras.append(name)
    pos = policy._groot_model.action_head.position_embedding
    pos.requires_grad_(True)
    pos.float()
    assert len(selected) == 7 and len(loras) > 0, (len(selected), len(loras))
    return {'projector_modules': selected, 'lora_modules': loras, 'rank': rank, 'alpha': rank,
            'embodiment': 31, 'dropout': 0.05}


def build(args, data):
    cfg = GrootConfig(device='cuda', base_model_path=str(args.base), chunk_size=HORIZON,
                      n_action_steps=HORIZON, tune_llm=False, tune_visual=False,
                      tune_projector=True, tune_diffusion_model=True, use_bf16=True,
                      push_to_hub=False, lora_rank=0)
    cfg.input_features = {'observation.state': PolicyFeature(FeatureType.STATE, (6,)),
                          **{'observation.images.' + c: PolicyFeature(FeatureType.VISUAL, (3, 224, 224)) for c in CAMERAS}}
    cfg.output_features = {'action': PolicyFeature(FeatureType.ACTION, (6,))}
    policy = GrootPolicy(cfg).to(device='cuda', dtype=torch.bfloat16)
    spec = adapt(policy, args.rank)
    pre, post = make_groot_pre_post_processors(cfg, data.stats)
    policy.train()
    return policy, pre, post, spec


def batch_at(data, points):
    samples = [data.sample_at(i, f) for i, f in points]
    return {k: (torch.cat([s[k] for s in samples]) if isinstance(samples[0][k], torch.Tensor)
                else [s[k][0] for s in samples]) for k in samples[0]}


def train_points(data, rng, count):
    points = []
    for _ in range(count):
        # Equal probability per episode; 75% uniform in time, 25% around grasp
        # and release. This is a declared training choice, never applied to test.
        i = int(rng.choice(data.meta['train']))
        last = data.rows[i]['frames'] - HORIZON
        if rng.random() < 0.25:
            event = int(rng.choice(data.meta['events_close_release'][i]))
            f = int(np.clip(event + rng.integers(-20, 11), 0, last))
        else:
            f = int(rng.integers(last + 1))
        points.append((i, f))
    return points


def validation_points(data):
    points = []
    for i in data.meta['val']:
        close, release = data.meta['events_close_release'][i]
        last = data.rows[i]['frames'] - HORIZON
        for phase, frame in [('start', 0), ('approach', close - 24),
                             ('grasp', close - 4), ('release', release - 4)]:
            points.append((i, int(np.clip(frame, 0, last)), phase))
    return points


@torch.inference_mode()
def evaluate(policy, pre, post, data, points, microbatch):
    was_training = policy.training
    policy.eval()
    errors, flow_losses, phases = [], [], []
    scale = (data.stats['action']['max'] - data.stats['action']['min']).numpy()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(20261221)
        for offset in range(0, len(points), microbatch):
            chunk = points[offset:offset + microbatch]
            raw = batch_at(data, [(i, f) for i, f, _ in chunk])
            packed = pre(raw)
            loss, _ = policy(packed)
            output = policy.predict_action_chunk(packed)
            b, t, d = output.shape
            pred = post(output.reshape(b*t, d)).reshape(b, t, d).float().cpu().numpy()
            assert pred.shape == (len(chunk), HORIZON, 6) and np.isfinite(pred).all()
            target = raw['action'].numpy()
            errors.extend(np.abs(pred - target))
            flow_losses.extend([float(loss)] * len(chunk))
            phases.extend(phase for _, _, phase in chunk)
    e = np.stack(errors)
    result = dict(windows=len(points), episodes=len({p[0] for p in points}),
                  flow_loss=float(np.mean(flow_losses)),
                  action_mae_per_joint=e.mean((0, 1)).tolist(),
                  first4_mae_per_joint=e[:, :4].mean((0, 1)).tolist(),
                  first4_normalized_mae=float((e[:, :4] / scale).mean()),
                  phase_first4_normalized_mae={p: float((e[np.array(phases) == p, :4] / scale).mean())
                                               for p in sorted(set(phases))},
                  sr=None)
    policy.train(was_training)
    return result


def compact_state(policy):
    return {n: p.detach().cpu().contiguous() for n, p in policy.named_parameters() if p.requires_grad}


def load_compact(policy, path):
    saved = load_file(str(path), device='cpu')
    params = {n: p for n, p in policy.named_parameters() if p.requires_grad}
    if saved.keys() != params.keys():
        raise ValueError('Compact checkpoint does not match adapter configuration')
    with torch.no_grad():
        for n, p in params.items():
            assert saved[n].shape == p.shape
            p.copy_(saved[n])


def canonical_state(policy):
    state = {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}
    for name, module in policy.named_modules():
        if isinstance(module, ActiveCategoryLinear):
            w, b = state[name + '.W'].float().clone(), state[name + '.b'].float().clone()
            w[31], b[31] = state.pop(name + '.active_W'), state.pop(name + '.active_b')
            state[name + '.W'], state[name + '.b'] = w, b
        elif isinstance(module, LoRALinear):
            w = state.pop(name + '.base.weight').float()
            a, b = state.pop(name + '.a'), state.pop(name + '.b')
            state[name + '.weight'] = (w + module.scale * (b @ a)).contiguous()
            if name + '.base.bias' in state:
                state[name + '.bias'] = state.pop(name + '.base.bias')
    return state


def export(policy, pre, post, target):
    if target.exists():
        raise ValueError(f'Export exists: {target}')
    if shutil.disk_usage(target.parent).free < 35 * 1024**3:
        raise RuntimeError('Less than 35 GiB free before portable model export')
    temp = target.with_name('.' + target.name + '.tmp')
    temp.mkdir()
    save_file(canonical_state(policy), str(temp / 'model.safetensors'), metadata={'format': 'pt'})
    policy.config.save_pretrained(temp)
    # Concrete dataclass serialization omits the registry discriminator in this
    # installed LeRobot version; the generic policy loader requires it.
    config_json = json.loads((temp / 'config.json').read_text())
    config_json['type'] = 'groot'
    write_json(temp / 'config.json', config_json)
    pre.save_pretrained(temp)
    post.save_pretrained(temp)
    temp.rename(target)


def save_checkpoint(policy, optim, rng, args, digest, step, metrics, best):
    target = args.out / f'step_{step:06d}'
    temp = args.out / f'.step_{step:06d}.tmp'
    temp.mkdir()
    save_file(compact_state(policy), str(temp / 'trainable.safetensors'))
    torch.save(dict(step=step, optimizer=optim.state_dict(), rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                    split_sha256=digest, best=best), temp / 'training_state.pt')
    write_json(temp / 'metrics.json', metrics)
    temp.rename(target)
    write_json(args.out / 'latest.json', dict(step=step, checkpoint=str(target), best=best))


def run(args):
    if args.microbatch < 1 or args.accumulation < 1 or args.steps < 1:
        raise ValueError('Invalid batch or training duration')
    data = SimData(args.split)
    digest = hashlib.sha256(args.split.read_bytes()).hexdigest()
    if len(data.meta['train']) != 800 or len(data.meta['val']) != 100 or len(data.meta['test']) != 100:
        raise ValueError('Unexpected blue-v1 split')
    if args.out.exists() and any(args.out.iterdir()) and not args.resume:
        raise ValueError('Refusing to overwrite an existing run')
    args.out.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.out).free < 40 * 1024**3:
        raise RuntimeError('Need 40 GiB free for compact checkpoints, two exports and OS reserve')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    free, total = torch.cuda.mem_get_info()
    if free < 8 * 1024**3:
        raise RuntimeError('Less than 8 GiB GPU memory free; shared GPU is busy')
    # Leave at least 1 GiB beyond current allocations of other processes.
    torch.cuda.set_per_process_memory_fraction(min(0.70, (free - 1024**3) / total))
    policy, pre, post, spec = build(args, data)
    params = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
    projectors = [p for n, p in params if not n.endswith(('.a', '.b'))]
    loras = [p for n, p in params if n.endswith(('.a', '.b'))]
    optim = torch.optim.AdamW([{'params': projectors, 'lr': 1e-4, 'peak_lr': 1e-4},
                               {'params': loras, 'lr': 5e-5, 'peak_lr': 5e-5}],
                              betas=(0.95, 0.999), weight_decay=1e-5, foreach=False)
    metadata = dict(base=str(args.base), base_revision=BASE_REVISION, split=str(args.split),
                    split_sha256=digest, seed=args.seed, steps=args.steps,
                    microbatch=args.microbatch, accumulation=args.accumulation,
                    effective_batch=args.microbatch*args.accumulation,
                    warmup_steps=min(500, max(1, args.steps // 20)), schedule='cosine_to_0.1',
                    projector_lr=1e-4, lora_lr=5e-5, trainable_parameters=sum(p.numel() for _, p in params),
                    adapter=spec, sampling='75% uniform episode/time, 25% +/-20/10 frames grasp/release',
                    validation='100 episodes x 4 fixed phases; no test content',
                    checkpoint_format='trainable.safetensors plus optimizer/RNG; pinned base required',
                    torch=torch.__version__, save_every=args.save_every,
                    source_code_sha256={f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                        for f in ('train_blue.py', 'train_sim.py')})
    start_step, best = 0, {'step': 0, 'score': 1e30}
    if args.resume:
        if args.resume.resolve().parent != args.out.resolve():
            raise ValueError('Resume must be inside the same experiment')
        prior = json.loads((args.out / 'run.json').read_text())
        if prior != metadata:
            raise ValueError('Resume configuration/source differs from original run')
        load_compact(policy, args.resume / 'trainable.safetensors')
        state = torch.load(args.resume / 'training_state.pt', weights_only=True, map_location='cpu')
        assert state['split_sha256'] == digest
        optim.load_state_dict(state['optimizer'])
        rng.bit_generator.state = state['rng']
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
        start_step, best = state['step'], state['best']
        print('RESUMED', start_step, flush=True)
    else:
        write_json(args.out / 'run.json', metadata)
    print('CONFIG', json.dumps(metadata), flush=True)
    validation = validation_points(data)
    if not args.resume:
        baseline = evaluate(policy, pre, post, data, validation if not args.smoke else validation[:4], args.microbatch)
        write_json(args.out / 'baseline.json', baseline)
        print('BASELINE', json.dumps(baseline), flush=True)
    start = time.monotonic()
    for step in range(start_step + 1, args.steps + 1):
        if shutil.disk_usage(args.out).free < 25 * 1024**3:
            raise RuntimeError('Stopped: 25 GiB OS reserve reached')
        progress = max(0, step - metadata['warmup_steps']) / max(1, args.steps - metadata['warmup_steps'])
        factor = min(1., step / metadata['warmup_steps']) * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
        for group in optim.param_groups:
            group['lr'] = group['peak_lr'] * factor
        optim.zero_grad(set_to_none=True)
        losses = []
        for _ in range(args.accumulation):
            raw = batch_at(data, train_points(data, rng, args.microbatch))
            packed = pre(raw)
            assert packed['action_mask'].shape == (args.microbatch, HORIZON, 32)
            assert int(packed['action_mask'].sum()) == args.microbatch * HORIZON * 6
            # Normalization/denormalization must preserve the complete 16-step chunk.
            if step == start_step + 1:
                restored = post(packed['action'][..., :6].reshape(-1, 6)).float().cpu()
                torch.testing.assert_close(restored, raw['action'].reshape(-1, 6), rtol=1e-5, atol=3e-5)
            loss, _ = policy(packed)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            (loss / args.accumulation).backward()
            losses.append(float(loss.detach()))
        grad = torch.nn.utils.clip_grad_norm_([p for _, p in params], 1., error_if_nonfinite=True)
        if not grad > 0:
            raise ValueError('Zero gradient')
        if args.smoke:
            for kind, group in [('projectors', projectors), ('lora', loras)]:
                assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in group), kind
        optim.step()
        if step == start_step + 1 or step % 25 == 0:
            status = dict(step=step, total_steps=args.steps, train_loss=float(np.mean(losses)),
                          grad_norm=float(grad), lr=optim.param_groups[0]['lr'],
                          seconds_per_update=(time.monotonic() - start)/(step - start_step),
                          peak_gpu_mib=torch.cuda.max_memory_allocated() // 2**20)
            write_json(args.out / 'status.json', status)
            print('TRAIN', json.dumps(status), flush=True)
        if step % args.save_every == 0 or step == args.steps or args.smoke:
            metrics = evaluate(policy, pre, post, data, validation if not args.smoke else validation[:4], args.microbatch)
            metrics['step'] = step
            if metrics['first4_normalized_mae'] < best['score']:
                best = {'step': step, 'score': metrics['first4_normalized_mae']}
                write_json(args.out / 'best.json', best)
            save_checkpoint(policy, optim, rng, args, digest, step, metrics, best)
            print('VALIDATION', json.dumps(metrics), 'BEST', best, flush=True)
            if args.stop_after == step:
                print('STOPPED AFTER CHECKPOINT', step, flush=True)
                return
            if args.smoke:
                # Check compact reload in place without consuming extra GPU memory.
                snapshot = {n: p.detach().clone() for n, p in params}
                with torch.no_grad():
                    for _, p in params:
                        p.add_(1)
                load_compact(policy, args.out / f'step_{step:06d}' / 'trainable.safetensors')
                for n, p in params:
                    torch.testing.assert_close(snapshot[n], p, rtol=0, atol=0)
                del snapshot
                if not args.resume:
                    export(policy, pre, post, args.out / 'export')
                print('SMOKE PASS: finite optimizer, both parameter groups, compact reload', flush=True)
                return
    export(policy, pre, post, args.out / 'final_model')
    if best['step'] != args.steps:
        load_compact(policy, args.out / f"step_{best['step']:06d}" / 'trainable.safetensors')
        export(policy, pre, post, args.out / 'best_model')
    else:
        (args.out / 'best_model').symlink_to('final_model', target_is_directory=True)
    write_json(args.out / 'complete.json', dict(steps=args.steps, best=best, sr=None))
    print('TRAINING COMPLETE', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--microbatch', type=int, default=2)
    p.add_argument('--accumulation', type=int, default=8)
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--seed', type=int, default=20261220)
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--resume', type=Path)
    p.add_argument('--stop-after', type=int)
    run(p.parse_args())
