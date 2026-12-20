"""Fine-tune base GR00T on the verified SO-101 sim split; never controls a robot."""
import argparse
import bisect
import hashlib
import json
import shutil
import time
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.groot.configuration_groot import GrootConfig
from lerobot.policies.groot.modeling_groot import GrootPolicy
from lerobot.policies.groot.processor_groot import make_groot_pre_post_processors

HORIZON = 16
CAMERAS = ('front', 'wrist')


class SimData:
    def __init__(self, path):
        self.path = path
        self.meta = json.loads(path.read_text())
        self.rows = self.meta['episodes']
        self.arrays = {}
        self.indices = {}
        self.totals = {}
        train_seeds = {self.rows[i]['seed'] for i in self.meta['train']}
        val_seeds = {self.rows[i]['seed'] for i in self.meta['val']}
        if train_seeds & val_seeds:
            raise ValueError('Training and validation seeds overlap')
        if set(self.meta['train']) & set(self.meta['val']):
            raise ValueError('Training and validation episodes overlap')
        if self.meta['fps'] != 30 or self.meta['cameras'] != list(CAMERAS):
            raise ValueError('Unexpected camera or frame-rate contract')
        stats = {k: {'min': np.full(6, np.inf), 'max': np.full(6, -np.inf)}
                 for k in ('observation.state', 'action')}
        for split in ('train', 'val'):
            endpoints = []
            total = 0
            for i in self.meta[split]:
                row = self.rows[i]
                arrays = {}
                for key in stats:
                    arrays_root = Path(self.meta.get('arrays_root', path.parent))
                    x = np.load(arrays_root / f'{i}_{key}.npy', allow_pickle=False)
                    if x.shape != (row['frames'], 6) or not np.isfinite(x).all():
                        raise ValueError(f'Invalid {key} in episode {i}')
                    arrays[key] = x
                    if split == 'train':
                        stats[key]['min'] = np.minimum(stats[key]['min'], x.min(axis=0))
                        stats[key]['max'] = np.maximum(stats[key]['max'], x.max(axis=0))
                for cam in CAMERAS:
                    filename, offset = row['videos'][cam]
                    if not Path(filename).is_file() or offset < 0:
                        raise ValueError(f'Invalid video for {i}: {filename}')
                if row['frames'] < HORIZON:
                    raise ValueError(f'Episode {i} is shorter than action horizon')
                self.arrays[i] = arrays
                total += row['frames'] - HORIZON + 1
                endpoints.append((total, i))
            self.indices[split] = endpoints
            self.totals[split] = total
        self.stats = {k: {name: torch.tensor(value, dtype=torch.float32)
                          for name, value in vals.items()} for k, vals in stats.items()}
        for key, vals in self.stats.items():
            if not torch.all(vals['max'] > vals['min']):
                raise ValueError(f'Degenerate normalization for {key}')

    def sample(self, split, index):
        endpoints = self.indices[split]
        if not 0 <= index < self.totals[split]:
            raise IndexError(index)
        position = bisect.bisect_right(endpoints, (index, float('inf')))
        end, episode = endpoints[position]
        previous = endpoints[position-1][0] if position else 0
        frame = index - previous
        return self.sample_at(episode, frame)

    def sample_at(self, episode, frame):
        row, arrays = self.rows[episode], self.arrays[episode]
        if not 0 <= frame <= row['frames'] - HORIZON:
            raise IndexError((episode, frame))
        batch = {
            'observation.state': torch.from_numpy(np.array(arrays['observation.state'][frame]))[None],
            'action': torch.from_numpy(np.array(arrays['action'][frame:frame+HORIZON]))[None],
            'task': [self.meta['task']],
        }
        for cam in CAMERAS:
            filename, offset = row['videos'][cam]
            target = offset + frame
            with av.open(filename) as video:
                stream = video.streams.video[0]
                stream.thread_count = 1
                timestamp = round(target / (30 * stream.time_base))
                video.seek(timestamp, stream=stream, backward=True)
                for image in video.decode(stream):
                    if image.pts == timestamp:
                        rgb = image.to_ndarray(format='rgb24')
                        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
                        batch['observation.images.' + cam] = torch.from_numpy(resized).permute(2, 0, 1)[None]
                        break
                    if image.pts > timestamp:
                        raise ValueError(f'Missing frame {target} in {filename}')
                else:
                    raise ValueError(f'Missing frame {target} in {filename}')
        return batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=('inspect', 'smoke', 'train'), required=True)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--seed', type=int, default=61400)
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--resume', type=Path, help='Complete checkpoint inside --out to resume')
    p.add_argument('--stop-after', type=int, help='Stop after this checkpoint, for a resumability test')
    args = p.parse_args()
    if args.steps < 1 or args.save_every < 1 or args.lr <= 0:
        p.error('steps, save-every and lr must be positive')
    if args.stop_after and (args.stop_after > args.steps or
                            (args.stop_after != args.steps and args.stop_after % args.save_every)):
        p.error('--stop-after must be a checkpoint step within the run')
    data = SimData(args.split)
    digest = hashlib.sha256(args.split.read_bytes()).hexdigest()
    print('split_sha256', digest, 'episodes', len(data.meta['train']), len(data.meta['val']),
          'valid_start_frames', data.totals, flush=True)
    if args.mode == 'inspect':
        for split in ('train', 'val'):
            for index in (0, data.totals[split] - 1):
                sample = data.sample(split, index)
                assert sample['action'].shape == (1, HORIZON, 6)
                print(split, 'index', index, 'sample_shapes', {k: tuple(v.shape) for k, v in sample.items() if isinstance(v, torch.Tensor)}, flush=True)
        return
    if not args.base.is_dir() or not torch.cuda.is_available():
        raise RuntimeError('Base GR00T files and CUDA are required')
    if args.resume and args.mode != 'train':
        p.error('--resume is only valid in train mode')
    start_step = 0
    resume_state = None
    if args.mode == 'train':
        if args.resume:
            if args.resume.resolve().parent != args.out.resolve():
                raise RuntimeError('Resume checkpoint must be directly inside the output directory')
            meta = json.loads((args.out / 'run.json').read_text())
            if (meta['split_sha256'] != digest or meta['seed'] != args.seed or
                meta['steps'] != args.steps or meta['lr'] != args.lr or
                meta['save_every'] != args.save_every):
                raise RuntimeError('Resume configuration differs from the original run')
            resume_state = torch.load(args.resume / 'training_state.pt', map_location='cpu', weights_only=True)
            start_step = int(resume_state['step'])
            if resume_state['split_sha256'] != digest or not 0 < start_step < args.steps:
                raise RuntimeError('Invalid checkpoint step or data split')
        elif args.out.exists() and any(args.out.iterdir()):
            raise RuntimeError('Output directory is not empty; refusing to overwrite or resume implicitly')
        reserve = 25 * 1024**3
        checkpoint_count = sum(1 for step in range(start_step + 1, args.steps + 1)
                               if step % args.save_every == 0 or step == args.steps)
        required = reserve + checkpoint_count * 10 * 1024**3
        free = shutil.disk_usage(args.out.parent).free
        if free < required:
            raise RuntimeError(f'Need {required / 1024**3:.1f} GiB free for checkpoints and reserve; have {free / 1024**3:.1f} GiB')
    torch.manual_seed(args.seed)
    cfg = GrootConfig(device='cuda', base_model_path=str(args.base), chunk_size=HORIZON,
                      n_action_steps=HORIZON, tune_llm=False, tune_visual=False,
                      tune_projector=True, tune_diffusion_model=False, use_bf16=True,
                      push_to_hub=False)
    cfg.input_features = {'observation.state': PolicyFeature(FeatureType.STATE, (6,)),
                          **{'observation.images.'+c: PolicyFeature(FeatureType.VISUAL, (3, 224, 224)) for c in CAMERAS}}
    cfg.output_features = {'action': PolicyFeature(FeatureType.ACTION, (6,))}
    policy = GrootPolicy(cfg).to(device='cuda', dtype=torch.bfloat16)
    # Explicitly limit tuning to input/output projectors; LeRobot 0.5.1
    # otherwise leaves the large VL self-attention and future tokens trainable.
    allowed = ('_groot_model.action_head.state_encoder.',
               '_groot_model.action_head.action_encoder.',
               '_groot_model.action_head.action_decoder.',
               '_groot_model.action_head.position_embedding.')
    for name, value in policy.named_parameters():
        value.requires_grad_(name.startswith(allowed))
    params = [v for v in policy.parameters() if v.requires_grad]
    if not params:
        raise RuntimeError('No projector parameters selected')
    for v in params:
        v.data = v.data.float()
    if args.resume:
        from safetensors.torch import load_model
        load_model(policy, str(args.resume / 'model.safetensors'), strict=True, device='cpu')
    print('trainable_parameters',sum(v.numel() for v in params),flush=True)
    pre, post = make_groot_pre_post_processors(cfg, data.stats)
    policy.train()
    policy._groot_model.action_head.vl_self_attention.eval()
    rng = np.random.default_rng(args.seed)
    if args.mode == 'smoke':
        batch = pre(data.sample('train', int(rng.integers(data.totals['train']))))
        assert batch['action_mask'].shape == (1, HORIZON, 32)
        assert int(batch['action_mask'].sum()) == HORIZON * 6
        loss, _ = policy(batch)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss')
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if not grad > 0:
            raise ValueError('Zero gradient')
        optim = torch.optim.AdamW(params, lr=args.lr, betas=(0.95, 0.999), weight_decay=1e-5, foreach=False)
        first = next(v for v in params if v.grad is not None and torch.count_nonzero(v.grad).item())
        index = first.grad.detach().abs().flatten().argmax()
        before = first.detach().flatten()[index].clone()
        optim.step()
        if not torch.isfinite(first).all() or torch.equal(before, first.detach().flatten()[index]):
            raise ValueError('Optimizer update was non-finite or did not change parameters')
        print('SMOKE PASS', 'loss', float(loss.detach()), 'grad_norm', float(grad),
              'optimizer_step', 'passed', 'peak_gpu_mib', torch.cuda.max_memory_allocated() // 2**20, flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = dict(base_revision='869830fc749c35f34771aa5209f923ac57e4564e',
                    split=str(args.split), split_sha256=digest, seed=args.seed,
                    steps=args.steps, batch_size=1, lr=args.lr, horizon=HORIZON,
                    train_episodes=len(data.meta['train']), validation_episodes=len(data.meta['val']),
                    trainable_prefixes=list(allowed), tune_diffusion_model=False, torch=torch.__version__)
    metadata['save_every'] = args.save_every
    if not args.resume:
        (args.out / 'run.json').write_text(json.dumps(metadata, indent=2))
    optim = torch.optim.AdamW(params, lr=args.lr, betas=(0.95, 0.999), weight_decay=1e-5, foreach=False)
    if resume_state is not None:
        optim.load_state_dict(resume_state['optimizer'])
        rng.bit_generator.state = resume_state['rng']
        torch.set_rng_state(resume_state['torch_rng'])
        torch.cuda.set_rng_state(resume_state['cuda_rng'])
        print('RESUMED', start_step, flush=True)
    start = time.monotonic()
    for step in range(start_step + 1, args.steps + 1):
        if step == start_step + 1 or step % 25 == 0:
            if shutil.disk_usage(args.out).free < 25 * 1024**3:
                raise RuntimeError('Stopped: less than 25 GiB free disk space')
        batch = pre(data.sample('train', int(rng.integers(data.totals['train']))))
        optim.zero_grad(set_to_none=True)
        loss, _ = policy(batch)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss')
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optim.step()
        if step == 1 or step % 25 == 0:
            print('step', step, 'loss', float(loss.detach()), 'grad', float(grad),
                  'seconds_per_step', (time.monotonic()-start)/(step-start_step), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            if shutil.disk_usage(args.out).free < 35 * 1024**3:
                raise RuntimeError('Stopped before saving: need 10 GiB for checkpoint plus 25 GiB reserve')
            policy.eval()
            val_rng = np.random.default_rng(args.seed + 1)
            val_losses = []
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(args.seed + 1)
                with torch.inference_mode():
                    for _ in range(8):
                        val_batch = pre(data.sample('val', int(val_rng.integers(data.totals['val']))))
                        val_loss, _ = policy(val_batch)
                        if not torch.isfinite(val_loss):
                            raise ValueError('Non-finite validation loss')
                        val_losses.append(float(val_loss))
            policy.train()
            policy._groot_model.action_head.vl_self_attention.eval()
            target = args.out / f'step_{step:06d}'
            temp = args.out / f'.step_{step:06d}.tmp'
            temp.mkdir()
            (temp / 'metrics.json').write_text(json.dumps({'step': step, 'validation_loss_mean': float(np.mean(val_losses)), 'validation_samples': 8}, indent=2))
            policy.save_pretrained(temp)
            pre.save_pretrained(temp)
            post.save_pretrained(temp)
            torch.save({'step': step, 'optimizer': optim.state_dict(), 'rng': rng.bit_generator.state,
                        'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(),
                        'split_sha256': digest}, temp / 'training_state.pt')
            temp.rename(target)
            print('saved', target, flush=True)
            if args.stop_after == step and step < args.steps:
                print('STOPPED AFTER CHECKPOINT', step, flush=True)
                return
    print('TRAINING COMPLETE', flush=True)


if __name__ == '__main__':
    main()
