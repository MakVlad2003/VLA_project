"""Run one GR00T checkpoint against the existing Isaac-only policy bridge."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.groot.modeling_groot import GrootPolicy
from lerobot.policies.groot import processor_groot  # registers saved processor steps
from lerobot.processor import PolicyProcessorPipeline
from lerobot.processor.converters import (
    batch_to_transition, transition_to_batch,
    policy_action_to_transition, transition_to_policy_action,
)

TASK = 'Pick up the purple cube and place it on the white napkin.'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--bridge-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=88000)
    args = p.parse_args()
    sys.path.insert(0, str(args.bridge_dir))
    from training_profile import CALIBRATION, encode_joints
    from eval_smol import trial

    cfg = PreTrainedConfig.from_pretrained(str(args.checkpoint))
    cfg.base_model_path = str(args.base)
    # Load into CPU first, then move in the checkpoint's BF16 precision.
    cfg.device = 'cpu'
    policy = GrootPolicy.from_pretrained(args.checkpoint, config=cfg, local_files_only=True, strict=True)
    policy.to(device='cuda', dtype=torch.bfloat16).eval()
    pre = PolicyProcessorPipeline.from_pretrained(
        pretrained_model_name_or_path=args.checkpoint,
        config_filename='policy_preprocessor.json',
        to_transition=batch_to_transition, to_output=transition_to_batch,
    )
    post = PolicyProcessorPipeline.from_pretrained(
        pretrained_model_name_or_path=args.checkpoint,
        config_filename='policy_postprocessor.json',
        to_transition=policy_action_to_transition, to_output=transition_to_policy_action,
    )
    if pre.steps[2].stats is None or post.steps[0].stats is None:
        raise RuntimeError('Checkpoint normalization statistics were not loaded')

    class Agent:
        label = 'groot_igor69raz'
        def __init__(self):
            self.policy = policy

        @torch.inference_mode()
        def predict(self, obs):
            state = encode_joints(obs['q'], 'state')
            batch = {'observation.state': torch.from_numpy(state)[None], 'task': [TASK]}
            for camera in ('front', 'wrist'):
                image = cv2.resize(obs[camera], (224, 224), interpolation=cv2.INTER_LINEAR)
                batch['observation.images.' + camera] = torch.from_numpy(image).permute(2, 0, 1)[None]
            raw = self.policy.predict_action_chunk(pre(batch))
            if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] < 15 or raw.shape[2] != 6:
                raise ValueError(f'Unexpected model output: {tuple(raw.shape)}')
            # Saved postprocessor selects the last timestep for 3D inputs; treat
            # each predicted step as a batch item to preserve the action chunk.
            target = post(raw[0, :15]).cpu().numpy().copy()
            scale = CALIBRATION['gripper']['action']
            target[:, 5] = (target[:, 5] - scale['carry_median']) / scale['units_per_degree']
            if target.shape != (15, 6) or not np.isfinite(target).all():
                raise ValueError('Non-finite or incorrectly shaped targets')
            return np.deg2rad(target)

    agent = Agent()
    start = time.monotonic()
    sample = agent.predict(dict(q=np.zeros(6), front=np.zeros((600, 768, 3), np.uint8), wrist=np.zeros((480, 640, 3), np.uint8)))
    print('preflight action shape', sample.shape, 'seconds', round(time.monotonic() - start, 2), flush=True)
    row = trial(agent, args.seed, None, action_steps=15)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix('.tmp')
    temp.write_text(json.dumps(row, indent=2, allow_nan=False))
    temp.replace(args.out)
    print(json.dumps(row, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
