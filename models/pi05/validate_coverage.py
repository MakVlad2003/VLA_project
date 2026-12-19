"""Evaluate the running sim expert's verified snapshots in a separate CPU process."""

import argparse
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import time
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from sim_dataset import CAMERAS, TASK, load_episodes, make_video_loader, require
from trajectory_metrics import EXECUTE, HORIZON, score, transition_scores, windows


ROOT = Path(os.environ.get("VLA_WORKSPACE", "/workspace")) / "storage"
RT = ROOT / "runtime/pi05-train"
RUN = "so101-sim-expert-coverage-20261217-continuation"
LAUNCH = RT / "launches" / RUN
LOG = RT / "logs" / RUN
OUT = RT / "eval" / RUN / "v2"
SEED = 61400


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class SimConnection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(RT / "sim-io.sock"))


def fetch(path, limit):
    for attempt in range(5):
        conn = SimConnection("localhost", timeout=120)
        try:
            conn.request("GET", "/data/" + path)
            response = conn.getresponse()
            if response.status != 200:
                raise OSError(f"{path}: HTTP {response.status}")
            data = response.read(limit + 1)
            require(len(data) <= limit, "Oversized dataset response")
            require(int(response.getheader("Content-Length", len(data))) == len(data), "Short response")
            return data
        except (OSError, http.client.HTTPException):
            if attempt == 4:
                raise
            time.sleep(10)
        finally:
            conn.close()


def load_validation(meta):
    path = LAUNCH / "sim_split.json"
    require(digest(path) == meta["split_sha256"], "Unexpected sim split")
    split = read(path)
    require(split["val"] == read(LOG / "split.json")["val"] and len(set(split["val"])) == 18,
            "Unexpected validation IDs")
    raw = load_episodes(split, fetch, validation_only=True)
    views = make_video_loader(fetch)
    episodes = {i: raw[i] for i in split["val"]}
    for index, episode in enumerate(episodes.values(), 1):
        views(episode)
        print(f"VIDEO {index}/{len(episodes)}", flush=True)
    return episodes


def build_policy(meta):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
    from transformers import AutoTokenizer

    base = ROOT / ".cache/huggingface/hub/models--lerobot--pi05_base/snapshots" / meta["base_revision"]
    require(digest(base / "model.safetensors") == meta["base_sha256"], "Base weights mismatch")
    tokenizer = RT / "tokenizer-google-openpi"
    source = read(tokenizer / "SOURCE.json")
    require(source["model_sha256"] == meta["tokenizer_sha256"], "Wrong tokenizer")
    for name in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
        require(digest(tokenizer / name) == source["file_sha256"][name], "Tokenizer files changed")
    tok = AutoTokenizer.from_pretrained(str(tokenizer), local_files_only=True, use_fast=False)
    features = {key: PolicyFeature(FeatureType.VISUAL, (3, 224, 224)) for key in CAMERAS}
    features["observation.state"] = PolicyFeature(FeatureType.STATE, (6,))
    cfg = PI05Config(device="cpu", dtype="bfloat16", input_features=features,
                     output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
                     chunk_size=HORIZON, n_action_steps=EXECUTE, empty_cameras=1,
                     freeze_vision_encoder=True, train_expert_only=True, push_to_hub=False)
    cfg.pretrained_path = base
    cfg.validate_features()
    stats = {k: {n: torch.tensor(a, dtype=torch.float32) for n, a in row.items()}
             for k, row in read(LOG / "train_stats.json").items()}
    with patch.object(AutoTokenizer, "from_pretrained", return_value=tok):
        pre, post = make_pi05_pre_post_processors(cfg, stats)
    model = PI05Policy(cfg)
    weights = model._fix_pytorch_state_dict_keys(load_file(str(base / "model.safetensors")), cfg)
    state = {k if k.startswith("model.") else "model." + k: v for k, v in weights.items()}
    sd = model.state_dict()
    for key in sd.keys() - state.keys():
        aliases = [k for k in state if k in sd and sd[k].data_ptr() == sd[key].data_ptr()]
        require(key.endswith(".embed_tokens.weight") and len(aliases) == 1
                and aliases[0].endswith(".lm_head.weight"), f"Missing base key {key}")
        state[key] = state[aliases[0]]
    model.load_state_dict(state, strict=True)
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    require(sum(p.numel() for p in params.values()) == meta["trainable"], "Unexpected expert size")
    for p in params.values():
        p.data = p.data.float()
    return model.eval(), params, pre, post


def snapshot(folder, meta):
    record = read(folder / "verified.json")
    step = int(folder.name.split("_")[-1])
    require(record["step"] == step and record["reloaded"], "Unverified snapshot")
    run = read(folder / "run.json")
    for key in ("base_sha256", "split_sha256", "tokenizer_sha256", "runner_sha256"):
        require(run[key] == meta[key], f"{key} mismatch")
    require(read(folder / "train_stats.json") == read(LOG / "train_stats.json"), "Stats mismatch")
    cfg = read(folder / "config.json")
    require(cfg["chunk_size"] == HORIZON and cfg["n_action_steps"] == EXECUTE
            and cfg["num_inference_steps"] == 10, "Action horizon mismatch")
    path = folder / "expert.safetensors"
    require(digest(path) == record["expert_sha256"], f"Corrupt snapshot {step}")
    # Release the file mapping immediately so the trainer can rotate the last checkpoint.
    return record, {k: v.clone() for k, v in load_file(str(path)).items()}


def model_input(episodes, rows):
    batch = {"task": [TASK] * len(rows)}
    for key in (*CAMERAS, "observation.state"):
        tensor = torch.from_numpy(np.stack([episodes[i][key][j] for i, j, _ in rows]))
        if key in CAMERAS:
            tensor = tensor.permute(0, 3, 1, 2).float().div_(255)
        batch[key] = tensor
    return batch


@torch.no_grad()
def evaluate(policy, episodes, checkpoint, batch_size):
    model, params, pre, post = policy
    record, weights = checkpoint
    step = record["step"]
    require(params.keys() == weights.keys(), "Expert parameter mismatch")
    for k, p in params.items():
        require(weights[k].shape == p.shape and weights[k].dtype == p.dtype, f"Expert mismatch: {k}")
        p.copy_(weights.pop(k))
    model.reset()
    refs = {i: e["action"] for i, e in episodes.items()}
    preds = {i: np.full_like(ref, np.nan) for i, ref in refs.items()}
    near, other = windows(refs)
    # Loss uses complete 50-target blocks only. The command errors include every frame.
    loss_rows = [(i, j, j + HORIZON) for i, a in refs.items() for j in range(0, len(a) - HORIZON + 1, HORIZON)]
    total = len(near) + len(other) + len(loss_rows)
    started, done, losses = time.monotonic(), 0, []
    print(f"BEGIN step={step} events={len(near)} commands={len(near)+len(other)} loss={len(loss_rows)}")
    torch.manual_seed(SEED + 19)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for stage, rows in (("events", near), ("trajectory", other), ("loss", loss_rows)):
            for offset in range(0, len(rows), batch_size):
                part = rows[offset:offset + batch_size]
                batch = model_input(episodes, part)
                if stage == "loss":
                    batch["action"] = torch.from_numpy(np.stack([refs[i][j:k] for i, j, k in part]))
                    per_item, _ = model(pre(batch), reduction="none")
                    losses.extend(per_item.tolist())
                else:
                    # Same noise for a given observation across checkpoints and batch sizes.
                    noise = torch.stack([torch.randn(HORIZON, model.config.max_action_dim,
                                         generator=torch.Generator().manual_seed(SEED + i * 10000 + j))
                                         for i, j, _ in part])
                    result = post(model.predict_action_chunk(pre(batch), noise=noise)).float().numpy()
                    require(result.shape == (len(part), HORIZON, 6) and np.isfinite(result).all(),
                            "Invalid prediction")
                    for (i, j, k), chunk in zip(part, result, strict=True):
                        preds[i][j:k] = chunk[:k - j]
                done += len(part)
                elapsed = time.monotonic() - started
                print(f"step={step} {stage} {done}/{total} elapsed={elapsed:.0f}s eta={elapsed*(total-done)/done:.0f}s",
                      flush=True)
            if stage == "events":
                timing = transition_scores(refs, preds)
                print("TIMING", step, timing, flush=True)
                save(OUT / f"timing_{step:06d}.json", {"step": step, "episodes": len(refs), **timing})
            if stage == "trajectory":
                metrics = score(refs, preds)
                print("TRAJECTORY", step, metrics, flush=True)
    metrics.update(loss=float(np.mean(losses)), loss_windows=len(losses))
    row = {"step": step, "expert_sha256": record["expert_sha256"], "metrics": metrics}
    save(OUT / f"step_{step:06d}.json", row)
    print("SCORED", step, json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    require(args.threads > 0 and args.batch > 0, "Invalid CPU settings")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    meta = read(LOG / "run.json")
    policy, episodes = None, None
    while True:
        resume = LOG / "resume"
        pending = {}
        for folder in sorted(resume.glob("best_*")) + sorted(resume.glob("step_*")):
            step = int(folder.name.split("_")[-1])
            dest = OUT / f"step_{step:06d}.json"
            if step in pending or dest.exists():
                continue
            try:
                pending[step] = snapshot(folder, meta)
                print("VERIFIED", step, flush=True)
            except FileNotFoundError:
                if folder.exists():
                    raise
                print("ROTATED_BEFORE_LOAD", step, flush=True)
        if pending and policy is None:
            policy = build_policy(meta)
            print("CPU_POLICY_READY", flush=True)
            episodes = load_validation(meta)
            print("VALIDATION_READY", flush=True)
        for checkpoint in pending.values():
            evaluate(policy, episodes, checkpoint, args.batch)
        if not args.watch or (not pending and (LAUNCH / "train.exit").is_file()):
            break
        if not pending:
            time.sleep(30)


if __name__ == "__main__":
    main()
