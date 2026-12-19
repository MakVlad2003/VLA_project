"""SO-101 π₀.₅ from the pinned base. No legacy expert or optimizer is loaded."""

from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from safetensors.torch import load_file

from blue_dataset import digest, require
from check_blue_pi05 import processors
from experiment import main

REVISION = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
SHA256 = "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f"


def gemma_attention(module, query, key, value, attention_mask, scaling, dropout=0., **kwargs):
    # Same grouped KV heads and additive mask as LeRobot's two-stream Gemma.
    # SDPA avoids storing the full [batch, heads, length, length] attention matrix.
    import torch.nn.functional as F
    from transformers.models.gemma.modeling_gemma import repeat_kv
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    if attention_mask is not None:
        attention_mask = attention_mask[..., :key.size(-2)]
        if attention_mask.stride(-2) % 8:
            attention_mask = F.pad(attention_mask, (0, (-key.size(-2)) % 8))[..., :key.size(-2)]
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask,
                                         dropout_p=dropout if module.training else 0., scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def build(storage, stats, device):
    base = storage / ".cache/huggingface/hub/models--lerobot--pi05_base/snapshots" / REVISION
    path = base / "model.safetensors"
    require(digest(path) == SHA256, "π₀.₅ base checksum mismatch")
    cfg, pre, post = processors(stats, device)
    cfg.pretrained_path = base
    if device == "cuda":
        from transformers.models.gemma import modeling_gemma
        modeling_gemma.eager_attention_forward = gemma_attention
    policy = PI05Policy(cfg)
    weights = policy._fix_pytorch_state_dict_keys(load_file(str(path), device="cpu"), cfg)
    fixed = {k if k.startswith("model.") else "model."+k: v for k, v in weights.items()}
    # A tied embedding can be serialized under its lm_head name only.
    expected = policy.state_dict()
    for key in expected.keys() - fixed.keys():
        aliases = [k for k in fixed if k in expected and expected[k].data_ptr() == expected[key].data_ptr()
                   and expected[k].shape == expected[key].shape]
        require(key.endswith(".embed_tokens.weight") and len(aliases) == 1
                and aliases[0].endswith("lm_head.weight"), f"missing π₀.₅ tensor {key}")
        fixed[key] = fixed[aliases[0]]
    policy.load_state_dict(fixed, strict=True)
    for name, param in policy.named_parameters():
        if param.requires_grad:
            require(".paligemma." not in name, "unexpected unfrozen backbone")
            param.data = param.data.float()
    return policy.to(device), pre, post


if __name__ == "__main__":
    main("pi05", REVISION, build)
