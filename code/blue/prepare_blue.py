"""Prepare an independent NFS training dataset from verified blue QC records."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import shutil
import time

import numpy as np

from blue_dataset import CAMERAS, FEATURES, SPLIT, SPLIT_SHA, TASK, check_identity, digest, require


def store(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == content, f"existing content differs: {path}")
        return
    temp = path.with_suffix(path.suffix + ".partial")
    with temp.open("wb") as stream:
        stream.write(content)
    # Publish only complete, bit-identical files. Never overwrite an existing version.
    require(temp.read_bytes() == content, f"readback failed: {path}")
    path.hardlink_to(temp)
    temp.unlink()


def prepare(source, dest, log, workers):
    require(digest(SPLIT) == SPLIT_SHA, "unknown reference split")
    require(dest.resolve() != source.resolve(), "use a separate training directory")
    rows = json.loads((source / "sources.json").read_bytes())["episodes"]
    reference = json.loads(SPLIT.read_bytes())
    published = json.loads((source / "sim/split.json").read_bytes())
    videos = [json.loads(line) for line in log.read_bytes().splitlines()]
    require(len(rows) == len(videos) == 1000 and published["task"] == TASK, "incomplete source")
    total = sum(v[k]["bytes"] for v in videos for k in CAMERAS) + sum(r["frames"]*48+256 for r in rows)
    require(shutil.disk_usage(dest).free > total + 1024**3, "insufficient space")
    for rel in ("sources.json", "sim/split.json", "progress.json"):
        store(dest / rel, (source / rel).read_bytes())

    def stage(i):
        row, verified = rows[i], videos[i]
        check_identity(i, row, reference["episodes"][i])
        require(verified["i"] == i, "video order")
        size = 0
        for key in (*FEATURES, *CAMERAS):
            if key in FEATURES:
                rel = f"sim/{i}_{key}.npy"
                expected = row["source_hash"][key]
            else:
                rel = f"videos/{i:04d}/{key}.mp4"
                expected = verified[key]["sha256"]
            target = dest / rel
            if target.is_file():
                require(digest(target) == expected, f"changed staged file: {rel}")
                size += target.stat().st_size
                continue
            content = (source / rel).read_bytes()
            require(hashlib.sha256(content).hexdigest() == expected, f"failed digest: {rel}")
            if key in FEATURES:
                values = np.load(io.BytesIO(content), allow_pickle=False)
                require(values.shape == (row["frames"], 6) and values.dtype == np.float32
                        and np.isfinite(values).all(), f"invalid array: {rel}")
            store(target, content)
            size += len(content)
        return size

    start = time.monotonic()
    size = 0
    with ThreadPoolExecutor(workers) as pool:
        for i, count in enumerate(pool.map(stage, range(1000)), start=1):
            size += count
            if i == 1 or i % 25 == 0:
                rate = size/(time.monotonic()-start)
                bar = "#" * int(30*i/1000)
                print(f"[{bar:<30}] {i}/1000 {size/2**30:.2f}/{total/2**30:.2f} GiB "
                      f"{rate/2**20:.1f} MiB/s ETA {max(0,total-size)/rate:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("video_log", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    prepare(args.source, args.dest, args.video_log, args.workers)
