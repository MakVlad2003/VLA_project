"""Run in the two LeRobot environments, compare actual SO-101 inputs without training."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoTokenizer

from blue_protocol import probes, verify_protocol
from blue_dataset import SPLIT_SHA, TASK, digest, events, read_arrays
from pi05.sim_dataset import CAMERAS, make_video_loader, require
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors


class OpenPITokenizer:
    """Read the OpenPI SentencePiece file directly in the offline 0.7 client."""

    def __init__(self, path):
        from sentencepiece import SentencePieceProcessor
        self.model = SentencePieceProcessor(model_file=str(path))

    def __call__(self, text, *, max_length, padding, padding_side, truncation, return_tensors):
        require((padding, padding_side, return_tensors) == ("max_length", "right", "pt"),
                "unexpected tokenizer settings")
        rows = self.model.encode([text] if isinstance(text, str) else text, add_bos=True)
        tokens = torch.full((len(rows), max_length), self.model.pad_id(), dtype=torch.long)
        mask = torch.zeros_like(tokens, dtype=torch.bool)
        for i, ids in enumerate(rows):
            require(len(ids) <= max_length, "prompt would be truncated")
            tokens[i, :len(ids)] = torch.tensor(ids)
            mask[i, :len(ids)] = True
        return {"input_ids": tokens, "attention_mask": mask}


def examples(root, manifest):
    def fetch(relative, limit):
        path = root / relative
        require(path.stat().st_size <= limit, "video too large")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == checks[relative], "wrong video")
        return data

    checks = {}
    load = make_video_loader(fetch)
    for i in [*probes(manifest["train"]), manifest["val"][0], manifest["val"][-1]]:
        row = manifest["episodes"][i]
        require(i in manifest["train"] or i in manifest["val"], "outside active split")
        ep = read_arrays(root, row)
        ep["video_segments"] = {}
        for key in CAMERAS:
            camera = key.rsplit(".", 1)[1]
            video = row["videos"][camera]
            path = video["path"]
            require(path == f"videos/{i:04d}/{camera}.mp4", "wrong blue clip")
            checks[path] = video["sha256"]
            ep["video_segments"][key] = (path, 0)
        load(ep)
        close, release = events(ep["action"])
        for t in (0, close - 3, release - 3, row["frames"] - 50):
            yield {"i": i, "t": t, "action": ep["action"][t:t+50].copy(),
                   "observation.state": ep["observation.state"][t].copy(),
                   **{key: ep[key][t].copy() for key in CAMERAS}}


def check(root, manifest):
    if "protocol" in manifest:
        verify_protocol(manifest)
    else:
        require(manifest["split_sha256"] == SPLIT_SHA, "wrong archive split")
    require(manifest["task"] == TASK
            and digest(root / "sim/split.json") == manifest["blue_split_sha256"], "wrong manifest")
    batch = list(examples(root, manifest))
    cfg, pre, post = processors(manifest["stats"], "cpu")
    return compare(batch, cfg, pre, post)


def processors(dataset_stats, device):
    features = {key: PolicyFeature(FeatureType.VISUAL, (3, 224, 224)) for key in CAMERAS}
    features["observation.state"] = PolicyFeature(FeatureType.STATE, (6,))
    dtype = torch.bfloat16 if version("lerobot") == "0.7.0" else "bfloat16"
    cfg = PI05Config(device=device, dtype=dtype, input_features=features,
                     output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
                     push_to_hub=False, chunk_size=50, n_action_steps=7, empty_cameras=1,
                     gradient_checkpointing=True, freeze_vision_encoder=True, train_expert_only=True)
    cfg.validate_features()
    stats = {key: {k: torch.tensor(v, dtype=torch.float32) for k, v in values.items()}
             for key, values in dataset_stats.items()}
    repo = Path("storage/runtime/pi05-train/tokenizer-google-openpi")
    meta = json.loads((repo / "SOURCE.json").read_bytes())
    for name in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
        require(digest(repo / name) == meta["file_sha256"][name], f"tokenizer mismatch {name}")
    if version("lerobot") == "0.7.0":
        tok = OpenPITokenizer(repo / "tokenizer.model")
    else:
        tok = AutoTokenizer.from_pretrained(repo, local_files_only=True, trust_remote_code=False, use_fast=False)
    with patch.object(AutoTokenizer, "from_pretrained", return_value=tok):
        pre, post = make_pi05_pre_post_processors(cfg, stats)
    if version("lerobot") == "0.7.0":
        from pi05.isaac_prompt import match_training_prompt
        pre = match_training_prompt(pre)
    else:
        require(version("lerobot") == "0.4.4", "unexpected LeRobot")
    return cfg, pre, post


def compare(batch, cfg, pre, post):
    inputs = {k: torch.from_numpy(np.stack([sample[k] for sample in batch]))
              for k in ("action", "observation.state", *CAMERAS)}
    for key in CAMERAS:
        inputs[key] = inputs[key].permute(0, 3, 1, 2).float().div_(255)
    original = inputs["action"].clone()
    result = pre(dict(inputs, task=[TASK] * len(batch)))
    recovered = post(result["action"].clone())
    torch.testing.assert_close(recovered, original, atol=1e-4, rtol=1e-5)
    keys = ("observation.state", "observation.language.tokens", "observation.language.attention_mask",
            "action", *CAMERAS)
    require(all(torch.isfinite(result[k]).all() for k in keys), "non-finite sample")
    require(result["action"].shape == (24, 50, 6), "wrong chunk")
    require(result["observation.state"].shape == (24, 6), "wrong state")
    for key in CAMERAS:
        torch.testing.assert_close(result[key], inputs[key], rtol=0, atol=0)
    require((result["observation.language.attention_mask"].sum(dim=-1) < cfg.tokenizer_max_length).all(),
            "check token truncation")
    print("Roundtrip max error", float((original-recovered).abs().max()))
    return {"indices": np.array([(s["i"], s["t"]) for s in batch]),
            "raw_action": original.numpy(), **{k: result[k].cpu().numpy() for k in keys}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = check(args.root, json.loads(args.manifest.read_bytes()))
    if version("lerobot") == "0.4.4":
        with args.reference.open("xb") as f:
            np.savez_compressed(f, **result)
    else:
        with np.load(args.reference, allow_pickle=False) as expected:
            for k, v in result.items():
                if k in ("observation.state", "action"):
                    np.testing.assert_allclose(v, expected[k], atol=1e-6, rtol=1e-6, err_msg=k)
                else:
                    np.testing.assert_array_equal(v, expected[k], err_msg=k)
    print("Verified", version("lerobot"), len(result["indices"]), "samples")
