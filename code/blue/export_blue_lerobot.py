"""Publish local LeRobotDataset v3 roots, with relative links to the verified blue MP4s."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.utils import (
    DEFAULT_EPISODES_PATH, DEFAULT_FEATURES, create_empty_dataset_info,
    get_hf_features_from_features, write_info, write_tasks,
)
from lerobot.datasets.video_utils import get_video_info

from blue_protocol import PARTS, verify_protocol
from blue_dataset import CAMERAS, FEATURES, JOINTS, TASK, digest, read_arrays, require


def sampled_rgb(job):
    """Sample one frame per train video at a reproducible time, one pixel per 4×4 block."""
    path, sha, tick, info = job
    require(digest(path) == sha, f"changed video {path}")
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        stream.thread_count = 1
        require(stream.codec.canonical_name == info["video.codec"] and stream.average_rate == 30
                and stream.width == info["video.width"] and stream.height == info["video.height"],
                f"inconsistent video: {path}")
        clip.seek(int(tick / 30 / stream.time_base), stream=stream)
        for frame in clip.decode(stream):
            t = frame.pts * frame.time_base * 30
            if t >= tick:
                require(t == tick, f"missing frame {tick}: {path}")
                image = frame.to_ndarray(format="rgb24")[::4, ::4]
                return np.stack([np.bincount(x.ravel(), minlength=256) for x in image.transpose(2, 0, 1)])
    raise ValueError(f"short video {path}")


def rgb_stats(hist):
    total = hist.sum(axis=1)
    x = np.arange(256) / 255.
    mean = hist @ x / total
    data = {"mean": mean, "std": np.sqrt(hist @ (x*x) / total - mean**2),
            "min": (hist > 0).argmax(axis=1) / 255.,
            "max": 1. - (hist[:, ::-1] > 0).argmax(axis=1) / 255.}
    return {k: v[:, None, None].tolist() for k, v in data.items()}


def describe(inputs, manifest):
    features = {k: {"dtype": "float32", "shape": (6,), "names": JOINTS} for k in FEATURES}
    stats = manifest["stats"].copy()
    ids = manifest["train"]
    rng = np.random.default_rng(61400)
    ticks = [int(rng.integers(manifest["episodes"][i]["frames"])) for i in ids]
    for camera in CAMERAS:
        key = f"observation.images.{camera}"
        info = get_video_info(inputs / f"videos/{ids[0]:04d}/{camera}.mp4")
        features[key] = {"dtype": "video", "names": ["height", "width", "channels"], "info": info,
                         "shape": (info["video.height"], info["video.width"], 3)}
        jobs = [(inputs / f"videos/{i:04d}/{camera}.mp4",
                 manifest["episodes"][i]["videos"][camera]["sha256"], t, info)
                for i, t in zip(ids, ticks, strict=True)]
        with ThreadPoolExecutor(4) as pool:
            hist = np.sum(list(pool.map(sampled_rgb, jobs)), axis=0)
        stats[key] = {**rgb_stats(hist), "count": [len(ids)]}
        print(camera, "train RGB samples", len(ids), flush=True)
    return {**features, **DEFAULT_FEATURES}, stats


def export(inputs, dest, group, manifest, sha, features, stats):
    ids = manifest[group]
    info = create_empty_dataset_info("v3.0", 30, features, use_videos=True, robot_type="so101_follower")
    schema = get_hf_features_from_features(features).arrow_schema
    rows = []
    offset = 0
    data = dest / info["data_path"].format(chunk_index=0, file_index=0)
    data.parent.mkdir(parents=True)
    with pq.ParquetWriter(data, schema, compression="zstd") as writer:
        for local, original in enumerate(ids):
            row = manifest["episodes"][original]
            require(row["i"] == original, "wrong source ID")
            n = row["frames"]
            arrays = read_arrays(inputs, row)
            columns = {k: pa.FixedSizeListArray.from_arrays(v.ravel(), 6) for k, v in arrays.items()}
            columns.update(timestamp=np.arange(n, dtype=np.float32)/30, frame_index=np.arange(n),
                           episode_index=np.full(n, local), index=np.arange(offset, offset+n),
                           task_index=np.zeros(n, dtype=np.int64))
            writer.write_table(pa.Table.from_pydict(columns, schema=schema))
            entry = {"episode_index": local, "tasks": [TASK], "length": n, "data/chunk_index": 0,
                     "data/file_index": 0, "dataset_from_index": offset, "dataset_to_index": offset+n,
                     "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0}
            for cam in CAMERAS:
                key = "observation.images." + cam
                video = dest / info["video_path"].format(video_key=key, chunk_index=0, file_index=local)
                video.parent.mkdir(parents=True, exist_ok=True)
                source = inputs / f"videos/{original:04d}/{cam}.mp4"
                require(source.is_file(), f"missing video {source}")
                video.symlink_to(os.path.relpath(source, video.parent))
                entry.update({f"videos/{key}/{k}": value for k, value in {
                    "chunk_index": 0, "file_index": local, "from_timestamp": 0., "to_timestamp": n/30
                }.items()})
            rows.append(entry)
            offset += n
    metadata = dest / DEFAULT_EPISODES_PATH.format(chunk_index=0, file_index=0)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), metadata)
    write_tasks(pd.DataFrame({"task_index": [0]}, index=pd.Index([TASK], name="task")), dest)
    (dest / "meta/stats.json").write_text(json.dumps(stats, allow_nan=False))
    info.update(total_episodes=len(ids), total_frames=offset, total_tasks=1,
                splits={group: f"0:{len(ids)}"})
    write_info(info, dest)
    mapping = {"manifest_sha256": sha, "partition": group, "source_ids": ids, "stats_from": "train"}
    (dest / "source_ids.json").write_text(json.dumps(mapping))
    print(group, len(ids), offset, flush=True)


def build(folder):
    folder = folder.resolve(strict=True)
    inputs = folder / "inputs"
    sha = digest(folder / "manifest.json")
    index = json.loads((folder / "index.json").read_bytes())
    manifest = json.loads((folder / "manifest.json").read_bytes())
    require(index["manifest_sha256"] == sha and manifest["task"] == TASK, "invalid dataset")
    if "protocol" in manifest:
        verify_protocol(manifest)
        partitions = PARTS
    else:
        require(set(manifest["train"]).isdisjoint(manifest["holdout"])
                and set(manifest["val"]) <= set(manifest["holdout"]), "invalid archive")
        partitions = ("train", "val")
    stage = folder / "lerobot.partial"
    dest = folder / "lerobot"
    require(not dest.exists(), "LeRobot export already exists")
    stage.mkdir()
    features, stats = describe(inputs, manifest)
    for group in partitions:
        export(inputs, stage / group, group, manifest, sha, features, stats)
    stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
