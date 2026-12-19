"""Exercise real PyTorch batches for both blue training environments, without a model update."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from blue_protocol import probes
from blue_training import BlueWindows, JEPA_CAMERAS, PI_CAMERAS, TASK, read_arrays, require


def schedules(ds):
    train = ds.coverage()
    anchored = ds.coverage(anchor_events=True)
    for indices in (train, anchored):
        require(len(indices) == len(set(indices)) == len(ds.ids)*32, "invalid schedule")
        require(Counter(i for i, t in indices) == Counter({i: 32 for i in ds.ids}), "uneven coverage")
        require(all(0 <= t <= ds.rows[i]["frames"]-ds.span for i, t in indices), "window overflow")
    require(train == ds.coverage(), "not reproducible")
    found = set(anchored)
    require(all((i, event - 3) in found for i in ds.ids for event in ds.switches[i]), "missed event")
    prefix = 10 if ds.profile == "pi05" else 7
    seen = [{i for i, t in active if 0 <= ds.switches[i][1] - t < prefix} for active in (train, anchored)]
    print(ds.profile, "episodes with release in executed prefix", [len(s) for s in seen], flush=True)


def check_loader(folder, profile, reference, models):
    if profile != "pi05":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "models/vla-jepa"))
        from check import local_config, make_vla_jepa_pre_post_processors
        cfg = local_config(models, "pretrain" if profile == "jepa-wm" else "so101")
    for group in ("train", "val"):
        ds = BlueWindows(folder, profile, group)
        if group == "train":
            schedules(ds)
        if profile != "pi05":
            stats = {k: {name: torch.tensor(v) for name, v in rec.items()} for k, rec in ds.stats.items()}
            pre, post = make_vla_jepa_pre_post_processors(cfg, stats)
        episodes = (probes(ds.ids) if group == "train" else [ds.ids[0], ds.ids[-1]])
        requests = []
        for i in episodes:
            c, r = ds.switches[i]
            last = ds.rows[i]["frames"] - ds.span
            requests.extend((i, t) for t in (0, c-3, r-3, last))
        loader = DataLoader(ds, batch_size=4, sampler=requests, num_workers=0)
        for i, batch in zip(episodes, loader, strict=True):
            require(batch["task"] == [TASK]*4 and batch["episode_index"].tolist() == [i]*4,
                    "wrong instruction or ID")
            t = batch["frame_index"].tolist()
            source = read_arrays(ds.root, ds.rows[i])
            labels = torch.from_numpy(np.stack([source["action"][s:s+ds.horizon] for s in t]))
            torch.testing.assert_close(batch["action"], labels, atol=0, rtol=0)
            torch.testing.assert_close(batch["observation.state"],
                                       torch.from_numpy(source["observation.state"][t]), atol=0, rtol=0)
            keys = PI_CAMERAS if profile == "pi05" else JEPA_CAMERAS
            size = (4, 3, 224, 224) if ds.context == 1 else (4, 8, 3, 224, 224)
            require(all(batch[k].shape == size and batch[k].min() >= 0 and batch[k].max() <= 1
                        for k in keys), "bad camera batch")
            require(not torch.equal(batch[keys[0]], batch[keys[1]]), "camera streams identical")
            if profile == "pi05":
                indices = np.flatnonzero(reference["indices"][:, 0] == i)
                np.testing.assert_array_equal(reference["indices"][indices, 1], t)
                for key in keys:
                    np.testing.assert_array_equal(batch[key].numpy(), reference[key][indices])
                np.testing.assert_array_equal(labels.numpy(), reference["raw_action"][indices])
            else:
                processed = pre(batch)
                restored = post(processed["action"].clone())
                bounds = stats["action"]
                torch.testing.assert_close(restored, labels.clamp(bounds["min"], bounds["max"]),
                                           atol=1e-4, rtol=1e-5)
                torch.testing.assert_close(restored[..., 5], labels[..., 5], atol=1e-4, rtol=1e-5)
        print(profile, group, "windows", len(ds), "verified", len(requests), flush=True)
        del ds, loader


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--pi05-reference", type=Path)
    target.add_argument("--jepa-models", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.pi05_reference:
        with np.load(args.pi05_reference, allow_pickle=False) as ref:
            check_loader(args.folder, "pi05", dict(ref), None)
    else:
        for mode in ("jepa", "jepa-wm"):
            check_loader(args.folder, mode, None, args.jepa_models)
