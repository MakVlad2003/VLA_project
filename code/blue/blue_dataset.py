"""Audit blue rerenders and optionally build the common SO-101 training manifest."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from pi05.sim_dataset import FEATURES, JOINTS, require, training_stats
from pi05.trajectory_metrics import events

TASK = "Pick up the purple cube and place it on the blue square."
RUN = "so101-sim-expert-coverage-20261217-continuation"
SPLIT = Path("storage/runtime/pi05-train/launches") / RUN / "sim_split.json"
SPLIT_SHA = "5b220ed73a7b57993bff02687f5c60950b44b1f49defbe47c201ce6c660a2726"
CAMERAS = ("front", "wrist")
RENDER = "blue_target_20261219"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_identity(i, row, old):
    require((row["i"], "so101_sim_" + row["run"], row["episode"], row["seed"], row["frames"])
            == (i, old["source"], old["episode"], old["seed"], old["frames"]), f"{i}: source mismatch")


def read_arrays(root, row):
    i = row["i"]
    result = {}
    for key in FEATURES:
        raw = (root / "sim" / f"{i}_{key}.npy").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == row["source_hash"][key], f"{i}: {key} digest")
        values = np.load(io.BytesIO(raw), allow_pickle=False)
        require(values.dtype == np.float32 and values.shape == (row["frames"], 6)
                and np.isfinite(values).all(), f"{i}: invalid {key}")
        result[key] = values
    return result


def check_video(root, row, published, full):
    i = row["i"]
    folder = root / "videos" / f"{i:04d}"
    capture = json.loads((folder / "complete.json").read_bytes())
    check = json.loads((root / "checks" / f"{i}.json").read_bytes())
    for data in (capture, check):
        require((data["i"], data["frames"]) == (i, row["frames"]), f"{i}: video identity")
    require(capture["visual_delay_frames"] == 1 and capture["appearance"]["target_color"] == "blue"
            and check["max_blue_pixels"]["front"] > 3000, f"{i}: color or timing")
    paths = {}
    for camera in CAMERAS:
        video = folder / f"{camera}.mp4"
        relative = video.relative_to(root).as_posix()
        require(video.stat().st_size > 0, f"{i}: empty {camera}")
        if published is not None:
            source, offset = published["videos"][camera]
            require(offset == 0 and Path(source).parts[-4:] == (RENDER, "videos", f"{i:04d}", video.name),
                    f"{i}: expected a separate blue video with offset 0")
        if full:
            require(digest(video) == check["sha256"][camera], f"{i}: {camera} hash")
        paths[camera] = {"path": relative, "sha256": check["sha256"][camera]}
    return paths


def audit(root, full):
    require(digest(SPLIT) == SPLIT_SHA, "unexpected reference split")
    reference = json.loads(SPLIT.read_bytes())
    source = json.loads((root / "sources.json").read_bytes())
    progress = json.loads((root / "progress.json").read_bytes())
    rows = source["episodes"]
    require(len(rows) == progress["total"] == 1000 and sum(e["frames"] for e in rows) == 445538,
            "incomplete numeric source")
    require(0 <= progress["verified"] <= len(rows)
            and progress["frames"] == sum(e["frames"] for e in rows[:progress["verified"]]),
            "inconsistent progress counter")
    split_path = root / "sim/split.json"
    published = json.loads(split_path.read_bytes()) if split_path.exists() else None
    if full:
        require(published is not None and progress["verified"] == 1000 and progress["frames"] == 445538,
                "render incomplete: no training manifest")
    if published is not None:
        require(published["source_split_sha256"] == source["split_sha256"]
                and published["target_color"] == "blue" and published["task"] == TASK
                and published["fps"] == 30 and published["visual_delay_frames"] == 1
                and published["joints"] == JOINTS and published["cameras"] == list(CAMERAS)
                and len(published["episodes"]) == 1000, "unexpected published split")
    train, holdout = (reference[k] for k in ("train", "holdout"))
    require({rows[i]["run"] for i in train}.isdisjoint(rows[i]["run"] for i in holdout),
            "source leakage")
    samples, records, releases = {}, [], []
    for i, (row, old) in enumerate(zip(rows, reference["episodes"], strict=True)):
        check_identity(i, row, old)
        rec = {key: row[key] for key in ("i", "run", "episode", "seed", "frames", "source_hash")}
        samples[i] = read_arrays(root, row)
        if i in train:
            _, release = events(samples[i]["action"])
            releases.append(release / row["frames"])
        if i < progress["verified"]:
            entry = published["episodes"][i] if published else None
            if entry is not None:
                require(all(entry[k] == row[k] for k in ("run", "episode", "seed", "frames")),
                        f"{i}: wrong video episode")
            rec["videos"] = check_video(root, row, entry, full)
        records.append(rec)
    print(json.dumps({"render": progress, "published": published is not None,
                      "checked_array_pairs": len(samples), "train": len(train),
                      "train_frames": sum(rows[i]["frames"] for i in train),
                      "release_fraction_p10_p50_p90": np.quantile(releases, [.1, .5, .9]).tolist(),
                      "verified_video_hashes": full}))
    if full:
        return {"task": TASK, "target_color": "blue", "fps": 30, "joints": JOINTS,
                "visual_delay_frames": 1, "render": RENDER,
                "cameras": list(CAMERAS), "episodes": records, "stats": training_stats(samples, train),
                "split_sha256": SPLIT_SHA, "scene_sha256": source["scene_sha256"],
                "sources_sha256": digest(root / "sources.json"), "blue_split_sha256": digest(split_path),
                **{k: reference[k] for k in ("train", "val", "holdout", "excluded_timing_mismatches")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="blue_target_20261219 directory")
    parser.add_argument("--manifest", type=Path, help="Hash all videos and write a new manifest")
    args = parser.parse_args()
    manifest = audit(args.root, args.manifest is not None)
    if args.manifest:
        content = json.dumps(manifest, allow_nan=False, sort_keys=True)
        with args.manifest.open("x") as stream:
            stream.write(content + "\n")
        print("Manifest SHA-256:", digest(args.manifest))
