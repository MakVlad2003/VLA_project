"""Verify compact resume and an ordinary merged GR00T export on recorded inputs."""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file, load_model

from train_blue import (ActiveCategoryLinear, LoRALinear, batch_at, build, load_compact,
                        write_json, SimData, GrootPolicy)
from lerobot.configs.policies import PreTrainedConfig
from lerobot.processor import PolicyProcessorPipeline
from lerobot.processor.converters import (batch_to_transition, transition_to_batch,
                                         policy_action_to_transition, transition_to_policy_action)


def unit_equivalence():
    from lerobot.policies.groot.action_head.flow_matching_action_head import CategorySpecificLinear
    original = CategorySpecificLinear(32, 6, 12).eval()
    active = ActiveCategoryLinear(original).eval()
    x, ids = torch.randn(2, 4, 6), torch.tensor([31, 31])
    torch.testing.assert_close(original(x, ids), active(x, ids), rtol=0, atol=0)
    active(x, ids).sum().backward()
    assert active.active_W.grad is not None and not active.W.requires_grad
    linear = torch.nn.Linear(6, 12).eval()
    lora = LoRALinear(linear, 4, 4).eval()
    torch.testing.assert_close(lora(x), linear(x), rtol=0, atol=0)
    with torch.no_grad():
        lora.b.normal_(std=0.01)
        merged = torch.nn.functional.linear(x, linear.weight + lora.scale * (lora.b @ lora.a), linear.bias)
    torch.testing.assert_close(lora(x), merged, rtol=1e-5, atol=1e-6)


@torch.inference_mode()
def predictions(policy, pre, post, raw):
    torch.manual_seed(814)
    output = policy.predict_action_chunk(pre(raw))
    shape = output.shape
    return post(output.reshape(-1, 6)).reshape(shape).float().cpu()


def main(args):
    unit_equivalence()
    meta = json.loads((args.run / 'run.json').read_text())
    data = SimData(Path(meta['split']))
    config = SimpleNamespace(base=Path(meta['base']), rank=meta['adapter']['rank'])
    policy, pre, post, spec = build(config, data)
    assert spec == meta['adapter']
    load_compact(policy, args.run / 'step_000001' / 'trainable.safetensors')
    state = torch.load(args.run / 'step_000001' / 'training_state.pt', weights_only=True, map_location='cpu')
    # Confirm all optimizer moments exist and are finite with the expected shapes.
    trainable = [p for p in policy.parameters() if p.requires_grad]
    assert len(state['optimizer']['state']) == len(trainable)
    for entry in state['optimizer']['state'].values():
        assert int(entry['step']) == 1
        assert torch.isfinite(entry['exp_avg']).all() and torch.isfinite(entry['exp_avg_sq']).all()
    i = data.meta['val'][0]
    points = [(i, 0), (i, int(data.meta['events_close_release'][i][0]) - 4)]
    raw = batch_at(data, points)
    reference = predictions(policy, pre, post, raw)
    del policy, pre, post
    gc.collect()
    torch.cuda.empty_cache()
    export = args.run / 'export'
    cfg = PreTrainedConfig.from_pretrained(str(export))
    cfg.base_model_path = meta['base']
    cfg.device = 'cpu'
    policy = GrootPolicy(cfg)
    saved = load_file(str(export / 'model.safetensors'), device='cpu')
    policy.load_state_dict(saved, strict=True, assign=True)
    policy.to(device='cuda')  # Preserve mixed FP32 projector / BF16 backbone weights.
    del saved
    pre = PolicyProcessorPipeline.from_pretrained(
        pretrained_model_name_or_path=export, config_filename='policy_preprocessor.json',
        to_transition=batch_to_transition, to_output=transition_to_batch)
    post = PolicyProcessorPipeline.from_pretrained(
        pretrained_model_name_or_path=export, config_filename='policy_postprocessor.json',
        to_transition=policy_action_to_transition, to_output=transition_to_policy_action)
    merged = predictions(policy, pre, post, raw)
    scale = data.stats['action']['max'] - data.stats['action']['min']
    delta = (merged - reference).abs()
    normalized = delta / scale
    print('MERGE DIFFERENCE', float(normalized.max()), delta.amax((0, 1)).tolist(), flush=True)
    assert float(normalized.max()) < 0.015, 'Merged export changed outputs by >1.5% action range'
    report = dict(status='passed', strict_standard_checkpoint_load=True, optimizer_moments_finite=True,
                  slice_and_lora_unit_equivalence=True, windows=len(points),
                  max_merge_difference_per_joint=delta.amax((0, 1)).tolist(),
                  max_merge_normalized_difference=float(normalized.max()),
                  note='BF16 merged and unmerged execution is not bitwise identical; SR unmeasured.')
    write_json(args.run / 'verification.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    main(p.parse_args())
