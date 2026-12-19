"""SO-101 VLA-JEPA from Pretrain. Keep the auxiliary video objective in the primary run."""

import torch

from check import (MODELS, REVISIONS, load_policy, local_config, make_vla_jepa_pre_post_processors)
from experiment import main


def patch_projection(self, tokens):
    # Qwen hands one C×T×H×W patch to each Conv3d call. Its single output
    # position is a dense projection with exactly the same weights and bias.
    layer = self.proj
    width = layer.weight[0].numel()
    return torch.nn.functional.linear(tokens.reshape(-1, width).to(layer.weight.dtype),
                                      layer.weight.flatten(1), layer.bias)


def use_patch_projection(policy):
    patch = policy.model.qwen.model.model.visual.patch_embed
    conv = patch.proj
    kernel = (patch.temporal_patch_size, patch.patch_size, patch.patch_size)
    if not (conv.kernel_size == conv.stride == kernel and conv.groups == 1
            and conv.padding == (0, 0, 0) and conv.dilation == (1, 1, 1)):
        raise ValueError("unexpected patch projection")
    patch.forward = patch_projection.__get__(patch)


def build(storage, stats, device):
    cfg = local_config(storage.parent / "vla-jepa/models", "pretrain")
    policy = load_policy(cfg, "pretrain")
    if device == "cuda":
        use_patch_projection(policy)
    cfg.device = device
    tensors = {k: {name: torch.tensor(v) for name, v in values.items()} for k, values in stats.items()}
    pre, post = make_vla_jepa_pre_post_processors(cfg, tensors)
    return policy.to(device), pre, post


if __name__ == "__main__":
    main("jepa-wm", REVISIONS[MODELS["pretrain"]], build)
