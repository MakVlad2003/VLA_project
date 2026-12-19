"""Prepare local --policy.path directories and exercise the stock LeRobot 0.7 factories on CPU."""

import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.processor.rename_processor import rename_stats
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch

from check import (IMAGES, MODELS, REVISIONS, VLAJEPAConfig, blue, local_config,
                   make_vla_jepa_pre_post_processors, require)


from blue_protocol import probes, verify_protocol

RENAME = dict(zip(("observation.images.front", "observation.images.wrist"), IMAGES, strict=True))
# LeRobot 0.7 ImagePrepProcessorStep treats every observation key containing
# "image" as pixels. Keep the 2-D boolean flags in complementary data.
RENAME.update({f"observation.images.{cam}_is_pad": f"{cam}_is_pad" for cam in blue.CAMERAS})


def prepare(models, path, name, manifest, sha):
    cfg = local_config(models, name)
    weights = cfg.pretrained_path / "model.safetensors"
    require(weights.is_file(), f"missing {weights}")
    cfg.save_pretrained(path)
    stats = {k: {s: torch.tensor(v) for s, v in values.items()}
             for k, values in manifest["stats"].items()}
    pre, post = make_vla_jepa_pre_post_processors(cfg, stats)
    pre.save_pretrained(path)
    post.save_pretrained(path)
    # No copy, patch or rewrite of upstream weights. LeRobot reinitializes the
    # mismatched projections for Pretrain when loading this initialization.
    (path / "model.safetensors").symlink_to(weights.resolve())
    (path / "source.json").write_text(json.dumps({
        "manifest_sha256": sha, "model": MODELS[name], "revision": REVISIONS[MODELS[name]],
        "rename_map": RENAME, "seed": 61400,
    }, indent=2))


def verify(path, folder, name, manifest, sha):
    torch.manual_seed(61400)
    source = json.loads((path / "source.json").read_bytes())
    require(source["manifest_sha256"] == sha and source["revision"] == REVISIONS[MODELS[name]]
            and source["rename_map"] == RENAME, "wrong local initialization")
    cfg = VLAJEPAConfig.from_pretrained(path, local_files_only=True)
    cfg.pretrained_path = path
    require(not cfg.push_to_hub and cfg.device == "cpu" and not cfg.use_relative_actions
            and not cfg.binarize_gripper_action and not cfg.pre_snap_gripper_action
            and cfg.enable_world_model == (name == "pretrain"), "unexpected configuration")
    train = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="local/blue-train", root=str(folder / "lerobot/train"),
                              video_backend="torchcodec", use_imagenet_stats=False),
        policy=cfg, rename_map=RENAME, seed=61400, num_workers=0, batch_size=2,
        output_dir=folder.parent / "unused-cpu-check",
    )
    train.validate()
    data = make_dataset(train)
    require(len(data) == sum(manifest["episodes"][i]["frames"] for i in manifest["train"])
            and data.num_episodes == len(manifest["train"]), "wrong training split")
    policy = make_policy(cfg=cfg, ds_meta=data.meta, rename_map=RENAME)
    policy.eval()
    require((cfg.action_dim, cfg.state_dim, cfg.resolved_gripper_dim) == (6, 6, 5), "wrong joint mapping")
    # Match the non-resume overrides in lerobot_train.py, including the dataset normalizers.
    stats = rename_stats(data.meta.stats, RENAME)
    common = {"stats": stats, "norm_map": cfg.normalization_mapping}
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=path, dataset_stats=stats,
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "normalizer_processor": {**common, "features": {**cfg.input_features, **cfg.output_features}},
            "rename_observations_processor": {"rename_map": RENAME},
        },
        postprocessor_overrides={"unnormalizer_processor": {**common, "features": cfg.output_features}},
    )
    indices = []
    for event, i in enumerate(probes(manifest["train"])[1:3]):
        row = manifest["episodes"][i]
        values = blue.read_arrays(folder / "inputs", row)
        t = blue.events(values["action"])[event] - 3
        local = manifest["train"].index(i)
        indices.append(data.meta.episodes[local]["dataset_from_index"] + t)
    raw = next(iter(DataLoader(data, sampler=indices, batch_size=2, num_workers=0)))
    labels = raw["action"].clone()
    states = raw["observation.state"].reshape(2, -1, 6)[:, 0].clone()
    batch = _preprocess_dataset_batch(raw, data.meta.camera_keys, RENAME, pre)
    require(batch["task"] == [blue.TASK]*2 and labels.shape == (2, 7, 6), "wrong text or labels")
    for cam in blue.CAMERAS:
        key = f"observation.images.{cam}_is_pad"
        torch.testing.assert_close(batch[RENAME[key]], raw[key])
    torch.testing.assert_close(batch["action_is_pad"], raw["action_is_pad"])
    torch.testing.assert_close(post(batch["action"].clone()), labels, atol=1e-4, rtol=1e-5)
    ready = policy._prepare_model_inputs(batch, training=True)
    state_stats = manifest["stats"]["observation.state"]
    expected = (states - torch.tensor(state_stats["mean"])) / torch.tensor(state_stats["std"])
    torch.testing.assert_close(ready["state"][:, 0], expected, atol=1e-4, rtol=1e-5)
    if cfg.enable_world_model:
        require(ready["videos"].shape == (2, 2, 8, 3, 224, 224), "wrong video length")
    obs = {"task": batch["task"], "observation.state": ready["state"][:, 0]}
    for c, key in enumerate(IMAGES):
        obs[key] = batch[key].reshape(2, -1, 3, 224, 224)[:, 0]
        for b in range(2):
            torch.testing.assert_close(ready["images"][b][c], obs[key][b])
    with torch.inference_mode():
        pred = post(policy.predict_action_chunk(obs, noise=torch.randn(2, 7, 6)))
    require(pred.shape == labels.shape and torch.isfinite(pred).all(), "bad CPU inference")
    print(name, "native dataset, policy, processor roundtrip and inference OK", tuple(pred.shape), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    folder = args.dataset.resolve()
    sha = blue.digest(folder / "manifest.json")
    manifest = json.loads((folder / "manifest.json").read_bytes())
    verify_protocol(manifest)
    require(sha == json.loads((folder / "index.json").read_bytes())["manifest_sha256"]
            and sha == json.loads((folder / "lerobot/train/source_ids.json").read_bytes())["manifest_sha256"],
            "inconsistent manifest")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        dest = args.output / name
        if dest.exists():
            verify(dest, folder, name, manifest, sha)
        else:
            with TemporaryDirectory(dir=args.output) as tmp:
                stage = Path(tmp) / name
                prepare(args.models, stage, name, manifest, sha)
                verify(stage, folder, name, manifest, sha)
                stage.rename(dest)
        gc.collect()


if __name__ == "__main__":
    main()
