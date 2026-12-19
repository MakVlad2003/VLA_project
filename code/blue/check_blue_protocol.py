"""Audit the shared release and export one epoch of model-independent sample indices."""

import argparse
import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from blue_dataset import FEATURES, digest, read_arrays, require, training_stats
from blue_protocol import PARTS, SPAN, WINDOWS, verify_protocol
from blue_training import BlueWindows, PROFILES


def check(folder, epoch, output):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    verify_protocol(manifest)
    index = json.loads((folder / "index.json").read_bytes())
    rows = manifest["episodes"]
    train = manifest["train"]
    arrays = {i: read_arrays(folder / "inputs", rows[i]) for i in train}
    require(training_stats(arrays, train) == manifest["stats"], "incorrect training statistics")
    for group in PARTS:
        root = folder / "lerobot" / group
        native = json.loads((root / "source_ids.json").read_bytes())
        stats = json.loads((root / "meta/stats.json").read_bytes())
        require(native["source_ids"] == manifest[group] and native["partition"] == group
                and native["manifest_sha256"] == digest(folder / "manifest.json"), "incorrect native split")
        require(all(stats[k] == manifest["stats"][k] for k in FEATURES), "statistics mismatch")
        if group == "train":
            reference = stats
        require(stats == reference, f"{group} has different statistics")
        expected = sum(rows[i]["frames"] - SPAN + 1 for i in manifest[group])
        for profile in PROFILES:
            data = BlueWindows(folder, profile, group)
            require(len(data) == expected, "different sample support")
        print(group, "eligible starts", expected)

    dataset = BlueWindows(folder, "pi05")
    schedule = dataset.coverage(epoch)
    native_order = dataset.native_order(epoch)
    require(len(schedule) == len(set(schedule)) == len(train)*WINDOWS, "duplicate window")
    require(Counter(i for i, t in schedule) == {i: WINDOWS for i in train}, "unequal exposure")
    require(all(0 <= t <= rows[i]["frames"] - SPAN for i, t in schedule), "cross-episode window")
    for profile in PROFILES:
        other = BlueWindows(folder, profile)
        require(other.coverage(epoch) == schedule and other.native_order(epoch) == native_order,
                f"{profile}: different training samples")
    table = pq.read_table(folder / "lerobot/train/data/chunk-000/file-000.parquet",
                          columns=["episode_index", "frame_index"])
    local = table["episode_index"].to_numpy()[native_order]
    times = table["frame_index"].to_numpy()[native_order]
    np.testing.assert_array_equal(np.column_stack((np.asarray(train)[local], times)), schedule)
    require(index["split_sha256"] == manifest["split_sha256"], "unexpected index")
    if output:
        with output.open("x", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["source_id", "frame_index", "episode_index", "lerobot_index"])
            for (i, t), episode, native in zip(schedule, local, native_order, strict=True):
                writer.writerow([i, t, episode, native])
        print(output.name, digest(output))
    print("verified shared order", epoch, len(schedule))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--output", type=Path, help="New CSV path on shared storage")
    args = parser.parse_args()
    check(args.folder, args.epoch, args.output)
