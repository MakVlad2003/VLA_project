"""Offline SmolVLA setup for blue SO-101. Start from the original base in every new run."""

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

from blue_dataset import digest, require
from experiment import main

REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
TOKENIZER = "4cde9d208e19519c36917aa170fffc7e381aa0ad"


def build(storage, stats, device):
    models = storage / "runtime/smolvla/models"
    base = models / "lerobot/smolvla_base" / REVISION
    tokenizer = models / "HuggingFaceTB/SmolVLM2-500M-Video-Instruct" / TOKENIZER
    require(digest(base / "model.safetensors") == "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb", "SmolVLA checksum mismatch")
    require(digest(tokenizer / "tokenizer.json") == "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a", "SmolVLM tokenizer changed")
    cfg = SmolVLAConfig.from_pretrained(base, local_files_only=True)
    cfg.device = device
    cfg.push_to_hub = False
    cfg.vlm_model_name = str(tokenizer)
    cfg.load_vlm_weights = False  # The full SmolVLA safetensors already contains the VLM.
    cfg.n_action_steps = 7
    cfg.input_features = {
        "observation.state": PolicyFeature(FeatureType.STATE, (6,)),
        "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 400, 512)),
        "observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, 384, 512)),
    }
    cfg.validate_features()
    require(cfg.chunk_size == 50 and cfg.action_feature.shape == (6,) and not cfg.adapt_to_pi_aloha,
            "wrong SmolVLA action space")
    policy = SmolVLAPolicy.from_pretrained(base, config=cfg, strict=True, local_files_only=True)
    tensors = {k: {name: torch.tensor(v) for name, v in values.items()} for k, values in stats.items()}
    pre, post = make_smolvla_pre_post_processors(cfg, tensors)
    return policy.to(device), pre, post


if __name__ == "__main__":
    main("smolvla", REVISION, build)
