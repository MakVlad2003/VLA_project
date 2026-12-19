"""One data protocol for three policies. Checking never trains or reads test predictions."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from blue_dataset import TASK, digest, require
from blue_protocol import PROTOCOL
from blue_training import BlueWindows

EXECUTE = 7
BATCH = 64
SEED = 61400


def precision(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


@torch.inference_mode()
def predict(bundle, raw, device):
    policy, pre, post = bundle
    # Strip labels and any future WM frames *before* image processing.
    inputs = {"task": list(raw["task"]), "observation.state": raw["observation.state"].clone()}
    for key, frames in raw.items():
        if key.startswith("observation.images."):
            inputs[key] = (frames[:, 0] if frames.ndim == 5 else frames).clone()
    require(len(inputs) == 4 and all(t == TASK for t in inputs["task"]), "bad prediction inputs")
    policy.eval()
    policy.reset()
    with precision(device):
        result = policy.predict_action_chunk(pre(inputs))
    actions = post(result.float()).cpu()
    require(actions.shape == (len(raw["task"]), policy.config.chunk_size, 6)
            and torch.isfinite(actions).all(), "bad policy output")
    return actions


def smoke(bundle, dataset):
    policy, pre, post = bundle
    i = dataset.ids[0]
    starts = [(i, s-3) for s in dataset.switches[i]]
    raw = next(iter(DataLoader(dataset, sampler=starts, batch_size=2)))
    expected = raw["action"].clone()
    with torch.inference_mode():
        prepared = pre(dict(raw))
        restored = post(prepared["action"].clone()).cpu()
        torch.testing.assert_close(restored, expected, rtol=1e-5, atol=1e-4)
        require(torch.isfinite(prepared["observation.state"]).all(), "non-finite normalized state")
        result = predict(bundle, raw, "cpu")
    print(dataset.profile, dataset.partition, "ID", i, "predictions", list(result.shape),
          "roundtrip max", (restored-expected).abs().max().item(), flush=True)


def main(profile, revision, build):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "train", "val", "test"))
    parser.add_argument("--run")
    parser.add_argument("--micro", type=int, choices=(1, 2, 4, 8, 16, 32, 64), default=2)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--until-overfit", action="store_true")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    storage = Path("storage").resolve(strict=True)
    data = storage / "data" / PROTOCOL
    require(os.environ.get("HF_HUB_OFFLINE") == "1", "run via code/blue/run.sh")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    train = BlueWindows(data, profile, "train")
    require(train.shared, "team split required")
    if args.mode == "check":
        require(not args.resume and not args.run, "check uses original weights")
        bundle = build(storage, train.stats, "cpu")
        print(profile, "initialization", revision, "split", digest(data / "split.json"), flush=True)
        smoke(bundle, train)
        smoke(bundle, BlueWindows(data, profile, "val"))
        return
    from fit import run_experiment
    run_experiment(args, storage, data, train, revision, build)
