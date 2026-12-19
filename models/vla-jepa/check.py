"""Offline CPU-only VLA-JEPA smoke test. Never trains or sends commands to hardware."""

import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.processor import load_pretrained_policy_processors
from lerobot.policies.vla_jepa import (
    VLAJEPAConfig,
    VLAJEPAPolicy,
    make_vla_jepa_pre_post_processors,
)

from blue_input import IMAGES, blue, get_inputs, require, window
from download import REVISIONS


MODELS = {"pretrain": "lerobot/VLA-JEPA-Pretrain", "so101": "coltonhabr/VLA-JEPA-SO101-30"}
REINIT = ["model.action_model." + m for m in ("action_encoder", "action_decoder", "state_encoder")]


def local_config(root, name):
    """Match the two published architectures and adapt the IO to six continuous joints."""
    def snapshot(repo):
        return root / repo / REVISIONS[repo]

    policy_path = snapshot(MODELS[name])
    cfg = VLAJEPAConfig.from_pretrained(policy_path, local_files_only=True)
    require(isinstance(cfg, VLAJEPAConfig) and tuple(cfg.image_features) == IMAGES,
            "unexpected policy or camera keys")
    cfg.device = "cpu"
    cfg.push_to_hub = False
    cfg.pretrained_path = policy_path
    cfg.qwen_model_name = str(snapshot(cfg.qwen_model_name))
    cfg.jepa_encoder_name = str(snapshot(cfg.jepa_encoder_name))
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))}
    cfg.set_dataset_feature_metadata({
        key: {"shape": (6,), "names": blue.JOINTS} for key in ("observation.state", "action")
    })
    cfg.gripper_dim = 5
    cfg.gripper_joint_names = ["gripper.pos"]
    cfg.pre_snap_gripper_action = cfg.binarize_gripper_action = False
    cfg.use_relative_actions = False
    cfg.reinit_modules = REINIT if name == "pretrain" else None
    # The published Pretrain predictor predates LeRobot's rotary fix (#4835).
    cfg.world_model_rope_legacy = cfg.enable_world_model
    cfg.causal_world_model_context = True
    cfg.validate_features()
    require((cfg.action_dim, cfg.state_dim, cfg.resolved_gripper_dim) == (6, 6, 5),
            "invalid SO-101 dimensions")
    require(cfg.action_delta_indices == list(range(7)) and cfg.n_action_steps == 7
            and cfg.observation_delta_indices == list(range(8 if name == "pretrain" else 1)),
            "unexpected time grid")
    return cfg


def load_policy(cfg, name):
    """Keep strict loading, including the exact list of pre-0.7 predictor keys."""
    if name == "so101":
        return VLAJEPAPolicy.from_pretrained(
            cfg.pretrained_path, config=cfg, strict=True, local_files_only=True
        )

    policy = VLAJEPAPolicy(cfg)
    weights = load_file(cfg.pretrained_path / "model.safetensors", device="cpu")
    initial = policy.state_dict()
    # See LeRobot v0.7.0 world_model.py. Both unused encoders were stored
    # by the original publisher even without extrinsic camera inputs.
    legacy = {f"model.video_predictor.{layer}.{key}"
              for layer in ("extrinsics_encoder", "state_encoder") for key in ("bias", "weight")}
    extra = weights.keys() - initial.keys()
    require(extra == legacy, f"unexpected predictor tensors: {sorted(extra)}")
    for key in legacy:
        del weights[key]
    require(weights.keys() == initial.keys(), f"missing weights: {sorted(initial.keys() - weights.keys())}")
    changed = {key for key, tensor in weights.items() if tensor.shape != initial[key].shape}
    expected = {
        "model.action_model.action_decoder.layer2.bias",
        "model.action_model.action_decoder.layer2.weight",
        "model.action_model.action_encoder.layer1.weight",
        "model.action_model.state_encoder.layer1.weight",
    }
    require(changed == expected, f"unexpected dimensions: {sorted(changed)}")
    for key in changed:
        weights[key] = initial[key]
    print("Omitted legacy tensors", sorted(legacy), "reinitialized", sorted(changed), flush=True)
    policy.load_state_dict(weights, strict=True)
    return policy.eval()


def check_model(models, name, data, inputs, processors_only, tmp):
    row, arrays, stats = inputs
    cfg = local_config(models, name)
    tensor_stats = {key: {k: torch.tensor(v) for k, v in values.items()}
                    for key, values in stats.items()}
    pre, post = make_vla_jepa_pre_post_processors(cfg, tensor_stats)
    # A saved checkpoint must retain our continuous gripper processing after reload.
    pre.save_pretrained(tmp)
    post.save_pretrained(tmp)
    restored_pre, restored_post = load_pretrained_policy_processors(Path(tmp))
    close, release = blue.events(arrays["action"])
    for step in (close, release):
        raw = window(data, row, arrays, step - 3, cfg.enable_world_model)
        original = raw["action"].clone()
        batch = pre(raw)
        torch.testing.assert_close(post(batch["action"].clone()), original, atol=1e-4, rtol=1e-5)
        restored = restored_pre(raw)
        torch.testing.assert_close(restored["observation.state"], batch["observation.state"])
        torch.testing.assert_close(restored["action"], batch["action"])
        torch.testing.assert_close(restored_post(restored["action"]), original, atol=1e-4, rtol=1e-5)
        state = raw["observation.state"]
        state_stats = tensor_stats["observation.state"]
        expected = (state - state_stats["mean"]) / state_stats["std"]
        torch.testing.assert_close(batch["observation.state"], expected, atol=1e-4, rtol=1e-5)
        require(batch["task"] == [blue.TASK], "wrong task text")
        require(batch["action"].shape == (1, 7, 6), "wrong action shape")
        require(not torch.equal(batch[IMAGES[0]], batch[IMAGES[1]]), "duplicate camera streams")
    del restored_pre, restored_post, restored
    gc.collect()
    print(name, "two cameras, state, task, close and release roundtrip including save/reload OK", flush=True)
    if processors_only:
        return
    policy = load_policy(cfg, name)
    require(not policy.training, "expected eval mode")
    # Verify the training input layout without running a loss or constructing an optimizer.
    prepared = policy._prepare_model_inputs(batch, training=True)
    require(prepared["state"].shape == (1, 1, 6), "wrong state encoder input")
    if cfg.enable_world_model:
        require(prepared["videos"].shape == (1, 2, 8, 3, 224, 224), "wrong video input")
    # Never supply labels or future frames to the policy during inference.
    observation = {"task": batch["task"], "observation.state": batch["observation.state"]}
    for index, key in enumerate(IMAGES):
        image = batch[key][:, 0] if cfg.enable_world_model else batch[key]
        require(image.shape == (1, 3, 224, 224), "wrong image shape")
        torch.testing.assert_close(prepared["images"][0][index], image[0])
        observation[key] = image
    policy.reset()
    with torch.inference_mode():
        output = policy.predict_action_chunk(observation, noise=torch.randn(1, 7, 6))
        require(output.shape == (1, 7, 6) and torch.isfinite(output).all(), "invalid action chunk")
        actions = post(output)
        require(actions.shape == (1, 7, 6) and torch.isfinite(actions).all(), "invalid commands")
    print(json.dumps({"checkpoint": name, "episode": row["i"], "frame": release - 3,
                      "world_model_loaded": cfg.enable_world_model, "device": cfg.device,
                      "predicted_shape": list(actions.shape), "finite": True}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--episode", type=int, default=12)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path)
    mode.add_argument("--preview", action="store_true", help="Check a rendered train sample only")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--processors-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    require((args.models / "manifest.json").is_file(), "download not verified")
    inputs = get_inputs(args.data, args.manifest, args.episode)
    for name in [args.model] if args.model else MODELS:
        torch.manual_seed(61400)
        # Safetensors can keep a memory map open. Release it before removing files on NFS.
        with TemporaryDirectory(dir=args.models.parent) as tmp:
            check_model(args.models, name, args.data, inputs, args.processors_only, tmp)
            gc.collect()


if __name__ == "__main__":
    main()
