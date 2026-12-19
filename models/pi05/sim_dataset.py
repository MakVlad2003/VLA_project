"""Read the verified SO-101 simulation manifest and its LeRobot v3 exports."""

import argparse
import io
import json
import random
import re
from collections import OrderedDict, defaultdict
from functools import lru_cache
from pathlib import Path


CAMERAS = ("observation.images.front", "observation.images.wrist")
FEATURES = ("observation.state", "action")
JOINTS = [
    f"{name}.pos"
    for name in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
]
TASK = "Pick up the purple cube and place it on the white napkin."
SOURCE_NAME = re.compile(r"so101_sim_\d{8}T\d{6}_\d{6}Z")
EXPORT_ROOT = Path("/home/makarov_vd/VLA_storage/data/exports")
FPS = 30


def require(condition, message):
    if not condition:
        raise ValueError(message)


def make_split(manifest, timing_mismatches=None, seed=61400):
    require(len(manifest) == 1000, "expected the verified 1000-episode sim manifest")
    timing_mismatches = timing_mismatches or {}
    excluded = {int(index) for index in timing_mismatches}
    require(excluded <= set(range(len(manifest))), "timing mismatch index outside manifest")
    episodes = []
    sources = defaultdict(list)
    source_episodes = set()
    for index, row in enumerate(manifest):
        source = Path(row["dataset"])
        episode = row["episode"]
        require(source.parent == EXPORT_ROOT and SOURCE_NAME.fullmatch(source.name), "unexpected export path")
        require(isinstance(episode, int) and episode > 0, "control episode in manifest")
        require(isinstance(row["frames"], int) and row["frames"] >= 50, "invalid episode length")
        require((source.name, episode) not in source_episodes, "duplicate source episode")
        source_episodes.add((source.name, episode))
        if index not in excluded:
            sources[source.name].append(index)
        episodes.append({"source": source.name, "episode": episode, "frames": row["frames"], "seed": row["seed"]})

    rng = random.Random(seed)
    group_names = sorted(sources)
    rng.shuffle(group_names)
    holdout = []
    for name in group_names:
        holdout.extend(sources[name])
        if len(holdout) >= 100:
            break
    held_out_ids = set(holdout)
    return {
        "seed": seed,
        "episodes": episodes,
        "train": [i for i in range(len(episodes)) if i not in held_out_ids and i not in excluded],
        "val": sorted(rng.sample(holdout, 18)),
        "holdout": sorted(holdout),
        "excluded_timing_mismatches": timing_mismatches,
    }


def load_episodes(split, fetch, *, validation_only=False):
    import numpy as np
    import pyarrow.parquet as pq

    selected = defaultdict(list)
    metadata = split["episodes"]
    require(len(metadata) == 1000, "unexpected split size")
    train, holdout = set(split["train"]), set(split["holdout"])
    excluded = {int(index) for index in split["excluded_timing_mismatches"]}
    require(train.isdisjoint(holdout) and (train | holdout).isdisjoint(excluded), "overlapping splits")
    require(train | holdout | excluded == set(range(len(metadata))), "incomplete sim partition")
    require(len(split["val"]) == 18 and set(split["val"]) <= holdout, "invalid monitoring subset")
    require({metadata[i]["source"] for i in train}.isdisjoint(metadata[i]["source"] for i in holdout), "source leakage")
    for index in (split["val"] if validation_only else split["train"] + split["val"]):
        selected[metadata[index]["source"]].append(index)

    episodes = {}
    metadata_columns = ["episode_index", "tasks", "length", "dataset_from_index", "dataset_to_index"]
    video_columns = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    metadata_columns += [f"videos/{camera}/{field}" for camera in CAMERAS for field in video_columns]
    data_columns = ["index", "episode_index", "frame_index", "timestamp", "task_index", *FEATURES]
    for source, indices in selected.items():
        require(SOURCE_NAME.fullmatch(source), f"invalid sim export: {source}")
        info = json.loads(fetch(f"{source}/meta/info.json", 65536))
        require((info["codebase_version"], info["fps"], info["total_tasks"]) == ("v3.0", FPS, 1), f"bad schema: {source}")
        require(all(info["features"][key]["names"] == JOINTS for key in FEATURES), f"joint order: {source}")
        table = pq.read_table(
            io.BytesIO(fetch(f"{source}/meta/episodes/chunk-000/file-000.parquet", 2 * 1024**2)),
            columns=metadata_columns, use_threads=False,
        )
        rows = {row["episode_index"]: row for row in table.to_pylist()}
        data = pq.read_table(
            io.BytesIO(fetch(f"{source}/data/chunk-000/file-000.parquet", 8 * 1024**2)),
            columns=data_columns, use_threads=False,
        )
        for index in indices:
            manifest = metadata[index]
            row = rows[manifest["episode"]]
            start, end = row["dataset_from_index"], row["dataset_to_index"]
            n = manifest["frames"]
            require(row["length"] == end - start == n and row["tasks"] == [TASK], f"episode metadata: {source}:{index}")
            episode = data.slice(start, n)
            require(np.array_equal(episode["index"].to_numpy(), np.arange(start, end)), f"dataset indices: {source}:{index}")
            require(np.all(episode["episode_index"].to_numpy() == manifest["episode"]), f"episode indices: {source}:{index}")
            require(np.all(episode["task_index"].to_numpy() == 0), f"task index: {source}:{index}")
            require(np.array_equal(episode["frame_index"].to_numpy(), np.arange(n)), f"frame indices: {source}:{index}")
            require(np.allclose(episode["timestamp"].to_numpy(), np.arange(n) / FPS, atol=1e-3), f"timestamps: {source}:{index}")
            values = {key: np.asarray(episode[key].to_pylist(), dtype=np.float32) for key in FEATURES}
            require(all(a.shape == (n, 6) and np.isfinite(a).all() for a in values.values()), f"invalid values: {source}:{index}")
            values["video_segments"] = {}
            for camera in CAMERAS:
                prefix = f"videos/{camera}/"
                video_path = info["video_path"].format(
                    video_key=camera, chunk_index=row[prefix + "chunk_index"], file_index=row[prefix + "file_index"],
                )
                video_start, video_end = row[prefix + "from_timestamp"], row[prefix + "to_timestamp"]
                require(abs(video_end - video_start - n / FPS) < 0.01, f"video duration: {source}:{index}:{camera}")
                values["video_segments"][camera] = (f"{source}/{video_path}", video_start)
            episodes[index] = values
    return episodes


def training_stats(episodes, train):
    import numpy as np

    stats = {}
    for key in FEATURES:
        values = np.concatenate([episodes[i][key] for i in train])
        q01, q99 = np.quantile(values, [0.01, 0.99], axis=0)
        require((q99 > q01).all(), f"zero quantile range: {key}")
        stats[key] = {
            name: value.tolist()
            for name, value in dict(min=values.min(0), max=values.max(0), mean=values.mean(0),
                                    std=values.std(0), q01=q01, q99=q99).items()
        }
    return stats


def make_video_loader(fetch, encoded_cache_bytes=None):
    import av
    import cv2
    import numpy as np

    @lru_cache(maxsize=4)
    def encoded_video(path):
        return fetch(path, 220 * 1024**2)

    cache = OrderedDict()
    cache_size = 0

    def read_video(path):
        nonlocal cache_size
        if encoded_cache_bytes is None:
            return encoded_video(path)
        if path in cache:
            cache.move_to_end(path)
            return cache[path]
        payload = fetch(path, 220 * 1024**2)
        if len(payload) <= encoded_cache_bytes:
            while cache_size + len(payload) > encoded_cache_bytes:
                cache_size -= len(cache.popitem(last=False)[1])
            cache[path] = payload
            cache_size += len(payload)
        return payload

    def load_views(episode):
        cv2.setNumThreads(1)
        n = len(episode["action"])
        for camera, (path, start) in episode["video_segments"].items():
            frames = np.zeros((n, 224, 224, 3), dtype=np.uint8)
            index = 0
            with av.open(io.BytesIO(read_video(path))) as video:
                stream = video.streams.video[0]
                stream.thread_count = 2
                if start > 0:
                    video.seek(int(start / stream.time_base), stream=stream, backward=True)
                for frame in video.decode(stream):
                    require(frame.time is not None, f"missing video timestamp: {path}")
                    if frame.time < start - 0.01:
                        continue
                    require(abs(frame.time - (start + index / FPS)) < 0.01, f"misaligned video: {path}:{index}")
                    ratio = max(frame.height, frame.width) / 224
                    height, width = int(frame.height / ratio), int(frame.width / ratio)
                    y, x = (224 - height) // 2, (224 - width) // 2
                    frames[index, y:y+height, x:x+width] = cv2.resize(
                        frame.to_ndarray(format="rgb24"), (width, height), interpolation=cv2.INTER_LINEAR,
                    )
                    index += 1
                    if index == n:
                        break
            require(index == n, f"short video: {path} ({index}/{n})")
            episode[camera] = frames

    return load_views


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--timing-mismatches", type=Path)
    args = parser.parse_args()
    timing_mismatches = json.loads(args.timing_mismatches.read_text()) if args.timing_mismatches else None
    result = make_split(json.loads(args.manifest.read_text()), timing_mismatches)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({key: len(result[key]) for key in ("train", "val", "holdout", "excluded_timing_mismatches")})
