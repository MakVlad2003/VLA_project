"""Reproducible, run-disjoint SO-101 protocol. The frozen IDs are shared across policies."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from pi05.sim_dataset import require

PROTOCOL = "blue-so101-v1"
FROZEN = Path(__file__).with_name("blue_split_v1.json")
PARTS = ("train", "val", "test")
SIZES = (800, 100, 100)
SEED = 20261219
SPAN = 50
WINDOWS = 32


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_groups(parts, rows):
    """Treat every launch and random seed as indivisible even if episode counts differ."""
    require(tuple(len(parts[k]) for k in PARTS) == SIZES, "wrong partition sizes")
    require(sorted(i for k in PARTS for i in parts[k]) == list(range(len(rows))), "bad ID coverage")
    for field in ("run", "seed"):
        seen = set()
        for key in PARTS:
            values = {rows[i][field] for i in parts[key]}
            require(seen.isdisjoint(values), f"{field} leakage in {key}")
            seen.update(values)


def verify_protocol(manifest):
    require(manifest["protocol"] == PROTOCOL and manifest["split_sha256"] == sha(FROZEN),
            "unexpected team protocol")
    plan = json.loads(FROZEN.read_bytes())
    require((plan["protocol"], plan["seed"], plan["span"], plan["windows_per_episode"])
            == (PROTOCOL, SEED, SPAN, WINDOWS), "protocol settings changed")
    for key in (*PARTS, "sources_sha256", "blue_split_sha256"):
        require(manifest[key] == plan[key], f"modified {key}")
    validate_groups(manifest, manifest["episodes"])


def probes(ids):
    """Choose CPU smoke samples by training position, never by historic source ID."""
    return [ids[0], ids[12], ids[len(ids)//2], ids[-1]]


def select(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["run"]].append(i)
    runs = list(groups.values())
    require(len(rows) == 1000 and len(runs) == len({r["seed"] for r in rows}) == 154,
            "unexpected source groups")
    xy = np.array([r["cube"] + r["target"] for r in rows])
    distance = np.linalg.norm(xy[:, :2] - xy[:, 2:], axis=1)
    # Choose only by scene metadata. No prediction, success, loss or held-out statistic is used.
    values = np.column_stack((xy, distance, [r["frames"] for r in rows]))
    thresholds = np.quantile(values, [.25, .5, .75], axis=0)
    flags = (values[:, None, :] <= thresholds).reshape(len(rows), -1)
    flags = np.column_stack((flags, xy[:, 3] > 90, xy[:, 3] < -90))
    counts = np.stack([flags[g].sum(axis=0) for g in runs])
    target = flags.mean(axis=0) * 100
    rng = np.random.default_rng(SEED)
    best = None
    for _ in range(4096):
        order = list(rng.permutation(len(runs)))
        parts = {}
        scores = []
        for key in ("val", "test"):
            selected = []
            remaining = 100
            for g in order:
                if len(runs[g]) <= remaining:
                    selected.append(g)
                    remaining -= len(runs[g])
                if not remaining:
                    break
            if remaining:
                break
            used = set(selected)
            order = [g for g in order if g not in used]
            skew = counts[selected].sum(axis=0) - target
            scores.append(np.sum(skew**2) + (len(selected)-15.4)**2)
            parts[key] = sorted(i for g in selected for i in runs[g])
        if len(parts) != 2:
            continue
        score = sum(scores)
        if best is None or score < best[0]:
            parts["train"] = sorted(i for g in order for i in runs[g])
            best = (score, parts)
    require(best is not None, "unable to allocate whole runs")
    validate_groups(best[1], rows)
    return best[1]


def plan(inputs):
    path = inputs / "sim/split.json"
    episodes = json.loads(path.read_bytes())["episodes"]
    parts = select(episodes)
    return {"protocol": PROTOCOL, "seed": SEED, "sources_sha256": sha(inputs / "sources.json"),
            "blue_split_sha256": sha(path), "span": SPAN, "windows_per_episode": WINDOWS,
            **{k: parts[k] for k in PARTS}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--freeze", type=Path, help="Create a new split file without overwriting existing IDs")
    args = parser.parse_args()
    result = plan(args.inputs)
    if args.freeze:
        with args.freeze.open("x") as stream:
            json.dump(result, stream)
            stream.write("\n")
    else:
        require(result == json.loads(FROZEN.read_bytes()), "does not reproduce frozen IDs")
    scenes = json.loads((args.inputs / "sim/split.json").read_bytes())["episodes"]
    for k in PARTS:
        group = [scenes[i] for i in result[k]]
        print(k, len(group), "runs", len({s["run"] for s in group}),
              "frames", sum(s["frames"] for s in group), "Y>90", sum(s["target"][1] > 90 for s in group))
