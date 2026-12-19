"""Seal the NFS dataset after reading back every file and reproducing train-only stats."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from blue_dataset import (CAMERAS, FEATURES, SPLIT_SHA, TASK, digest, events, read_arrays,
                          require, training_stats)
from prepare_blue import store


def verify(inputs, row):
    i = row["i"]
    arrays = read_arrays(inputs, row)
    close, release = events(arrays["action"])
    for camera in CAMERAS:
        video = row["videos"][camera]
        expected = f"videos/{i:04d}/{camera}.mp4"
        require(video["path"] == expected and digest(inputs / expected) == video["sha256"],
                f"{i}: staged {camera} mismatch")
    return arrays, [close, release]


def finalize(folder, audit_dir):
    inputs = folder / "inputs"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    summary = json.loads((audit_dir / "summary.json").read_bytes())
    require(not summary["review"], f"review: {list(summary['review'])}")
    require(summary["manifest_sha256"] == digest(folder / "manifest.json")
            and digest(inputs / "sim/split.json") == manifest["blue_split_sha256"]
            and digest(inputs / "sources.json") == manifest["sources_sha256"]
            and manifest["split_sha256"] == SPLIT_SHA and manifest["task"] == TASK, "provenance")
    rows = manifest["episodes"]
    require(len(rows) == 1000 and sum(row["frames"] for row in rows) == 445538, "incomplete manifest")
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda row: verify(inputs, row), rows))
    signals, switches = zip(*results, strict=True)
    require(training_stats(signals, manifest["train"]) == manifest["stats"], "incorrect stats")
    # Report held-out values beyond the training support. Never fit a scaler to val.
    outside = {}
    for key in FEATURES:
        values = np.concatenate([signals[i][key] for i in manifest["val"]])
        stats = manifest["stats"][key]
        outside[key] = ((values < stats["min"]) | (values > stats["max"])).sum(axis=0).tolist()
    record = {"manifest_sha256": summary["manifest_sha256"], "summary_sha256": digest(audit_dir / "summary.json"),
              "counts": summary["counts"], "validation_outside_training_minmax": outside,
              "events_close_release": switches}
    store(folder / "index.json", (json.dumps(record, sort_keys=True, allow_nan=False)+"\n").encode())
    print("Index", digest(folder / "index.json"), "out-of-range val", outside)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("audit_dir", type=Path)
    args = parser.parse_args()
    finalize(args.folder, args.audit_dir)
