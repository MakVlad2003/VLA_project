"""Join the two independent decodes, Parquet/trajectory audit and frozen training split."""

import argparse
import csv
from itertools import islice
import json
from pathlib import Path

import numpy as np

from blue_dataset import CAMERAS, SPLIT, SPLIT_SHA, TASK, digest, require
from pi05.sim_sampling import episode_balanced_windows


def quantiles(x):
    return np.percentile(x, [0, 5, 50, 95, 100], axis=0).tolist()


def motion_agreement(new, old):
    """Lag of old vs new frame differences. Positive lag means new rendering is later."""
    x, y = np.asarray(old), np.asarray(new)
    require(x.shape == y.shape and x.ndim == 1 and x.size >= 16, "invalid motion series")
    scores = np.array([np.corrcoef(x[3:-3], y[3+k:len(y)-3+k])[0, 1] for k in range(-3, 4)])
    require(np.isfinite(scores).all(), "motion not identifiable")
    return int(scores.argmax())-3, float(scores[3])


def check_split(manifest, split, scenes):
    train, val, hold = (manifest[k] for k in ("train", "val", "holdout"))
    ignored = set(map(int, manifest["excluded_timing_mismatches"]))
    require((len(train), len(val), len(hold)) == (895, 18, 101)
            and len(set(val)) == 18 and set(val) <= set(hold)
            and sorted(train + hold + list(ignored)) == list(range(1000)), "broken partition")
    for k in ("train", "val", "holdout", "excluded_timing_mismatches"):
        require(manifest[k] == split[k], f"split differs: {k}")
    rows = manifest["episodes"]
    for field in ("run", "seed"):
        require({rows[i][field] for i in train}.isdisjoint(rows[i][field] for i in hold),
                f"{field} leakage")
    for field in ("action", "observation.state"):
        require(len({r["source_hash"][field] for r in rows}) == 1000, f"duplicate {field}")
    video_hashes = [r["videos"][cam]["sha256"] for r in rows for cam in CAMERAS]
    require(len(set(video_hashes)) == 2000, "duplicate clip")
    layout = np.array([[r["cube"], r["target"]] for r in scenes])
    # Require both planar locations to be close to the same training layout.
    nearest = np.linalg.norm(layout[hold, None] - layout[train], axis=3).max(axis=2).min(axis=1)
    require(nearest.min() > 0, "identical held-out layout")
    return quantiles(nearest)


def exposure(manifest, records, seed):
    train = manifest["train"]
    episodes = {r["i"]: {"source": "so101_sim_" + r["run"], "frames": r["frames"]}
                for r in manifest["episodes"]}
    sampler = episode_balanced_windows(episodes, train, 50, seed)
    windows = list(islice(sampler, len(train)*32))
    require(len(set(windows)) == len(windows), "duplicate sample in the first coverage pass")
    offsets = np.array([records[i]["release"]-start for i, start in windows])
    result = {"total": len(windows)}
    for length in (7, 10, 50):
        seen = (offsets >= 0) & (offsets < length)
        ids = np.array([i for i, _ in windows])
        result[f"first_{length}"] = {"windows": int(seen.sum()), "episodes": len(set(ids[seen]))}
    return result


def episode_row(record, new, old, sample):
    i = record["i"]
    require(i == new["i"] == old["i"] == sample["i"], f"{i}: source order")
    row = {**record, "method": new["method"], "success": old["success"],
           "gap_mm": old["gap_mm"], "slip_mm": old["slip_mm"]}
    for key in ("GRIPPER_CLOSING", "GRIPPER_OPENING", "OPEN_OBSERVED"):
        row[key] = old["events"][key]
    row["command_after_event"] = record["release"] - row["GRIPPER_OPENING"]
    row["stable_geometry"] = (row["carried_mm"] >= 35 and row["margin_2s_mm"] >= 2
                              and row["height_2s_mm"] < 3 and row["drift_2s_mm"] < 3
                              and row["gap_mm"] >= 50 and row["open_angle_deg"] > 30)
    for camera in CAMERAS:
        current, previous = new[camera], old[camera]
        require(current["frames"] == previous["frames"] == sample["frames"] == row["n"]
                and current["sha256"] == sample["videos"][camera]["sha256"],
                f"{i}: clip or length mismatch")
        lag, corr = motion_agreement(current["motion"], previous["motion"])
        colors = current["blue"]
        area = 768*600 if camera == "front" else 640*480
        row[camera+"_lag"] = lag
        row[camera+"_correlation"] = corr
        row[camera+"_repeat_count"] = len(current["identical"])
        row[camera+"_min_std"] = current["std_min"]
        for key, t in (("home", 0), ("close", row["close"]), ("release", row["release"]),
                       ("end", row["n"]-1)):
            row[f"{camera}_{key}_blue_pct"] = 100 * colors[str(t)][0] / area
    return row


def build(root, folder, manifest_path):
    split = json.loads(SPLIT.read_bytes())
    manifest = json.loads(manifest_path.read_bytes())
    pub = json.loads((root / "sim/split.json").read_bytes())
    require(digest(SPLIT) == manifest["split_sha256"] == SPLIT_SHA
            and manifest["task"] == pub["task"] == TASK
            and digest(root / "sim/split.json") == manifest["blue_split_sha256"]
            and digest(root / "sources.json") == manifest["sources_sha256"], "source changed")
    nearest = check_split(manifest, split, pub["episodes"])
    motion = json.loads((folder / "motion.json").read_bytes())
    require(motion["stats"] == manifest["stats"], "training stats mismatch")
    with (folder / "video.jsonl").open() as new, (folder / "original.jsonl").open() as old:
        rows = [episode_row(r, json.loads(n), json.loads(o), m)
                for r, n, o, m in zip(motion["episodes"], new, old, manifest["episodes"], strict=True)]
    require(len(rows) == 1000 and sum(r["n"] for r in rows) == 445538, "incomplete audit")
    for row in rows:
        i = row["i"]
        row["partition"] = ("train" if i in manifest["train"] else "val" if i in manifest["val"]
                            else "reserve" if i in manifest["holdout"] else "excluded")
    summary = {
        "manifest_sha256": digest(manifest_path), "source_groups": motion["source_groups"],
        "previous_timing_exclusions": motion["old_timing"], "nearest_mm": nearest,
        "exposure": exposure(manifest, rows, split["seed"]),
        "percentiles": [0, 5, 50, 95, 100], "counts": {}, "review": {}, "metrics": {},
    }
    for group in ("train", "val", "reserve", "excluded"):
        subset = [r for r in rows if r["partition"] == group]
        summary["counts"][group] = [len(subset), sum(r["n"] for r in subset)]
    for key in rows[0]:
        vals = [r[key] for r in rows]
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals):
            summary["metrics"][key] = quantiles(vals)
    for r in rows:
        checks = {"source_success": r["success"], "geometry": r["stable_geometry"],
                  "HOME": r["home_error_deg"] <= .5, "opening": r["open_delay"] is not None,
                  "event_order": r["GRIPPER_CLOSING"] <= r["close"] < r["GRIPPER_OPENING"]
                                 <= r["release"] <= r["OPEN_OBSERVED"],
                  "layout": max(r["cube_xy_residual_mm"], r["target_xy_residual_mm"]) < 1}
        for camera in CAMERAS:
            checks[camera+"_timing"] = r[camera+"_lag"] == 0
            checks[camera+"_static"] = r[camera+"_min_std"] > 0
            checks[camera+"_repeat"] = r[camera+"_repeat_count"] == 0
        for key, passes in checks.items():
            if not passes:
                summary["review"].setdefault(key, []).append(r["i"])
    return rows, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    rows, summary = build(args.root, args.folder, args.manifest)
    with (args.folder / "episodes.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (args.folder / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print("Review counts", {k: len(v) for k, v in summary["review"].items()})
