"""Adapt LeRobot 0.7 inference to the state prompt used in our 0.4.4 π0.5 runs."""

from dataclasses import dataclass

import torch.nn.functional as F
from lerobot.policies.pi05.processor_pi05 import (
    OBS_STATE,
    Pi05PrepareStateTokenizerProcessorStep,
    TransitionKey,
)


@dataclass
class TrainingPrompt(Pi05PrepareStateTokenizerProcessorStep):
    """Only pad the normalized state *inside* the prompt, as in the training code."""

    def __call__(self, transition):
        obs_key = TransitionKey.OBSERVATION
        obs = transition[obs_key]
        state = obs[OBS_STATE]
        if state.ndim != 2 or state.shape[-1] != 6 or self.max_state_dim != 32:
            raise ValueError(f"Expected SO-101 [B,6] and a 32-value prompt, got {state.shape}")
        padded = F.pad(state, (0, self.max_state_dim - state.shape[-1]))
        prepared = super().__call__({**transition, obs_key: {**obs, OBS_STATE: padded}})
        prepared[obs_key] = obs
        return prepared


def match_training_prompt(pre):
    """Adapt only the supplied processor pipeline. No global class or checkpoint changes."""
    steps = list(pre.steps)
    indices = [i for i, step in enumerate(steps) if isinstance(step, Pi05PrepareStateTokenizerProcessorStep)]
    if len(indices) != 1:
        raise ValueError("Expected exactly one π0.5 prompt processor")
    idx = indices[0]
    old = steps[idx]
    if not getattr(old, "include_state_in_prompt", True) or old.max_state_dim != 32:
        raise ValueError("Incompatible π0.5 state representation")
    steps[idx] = TrainingPrompt(max_state_dim=old.max_state_dim, task_key=old.task_key)
    pre.steps = steps
    return pre
