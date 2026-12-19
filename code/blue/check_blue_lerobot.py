"""Cross-check local v3 files and their actual LeRobot 0.4.4 / 0.7.0 readers on CPU."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from blue_protocol import PARTS, probes, verify_protocol
from blue_dataset import CAMERAS, FEATURES, JOINTS, TASK, digest, read_arrays, require


def verify_tables(root, folder, manifest, group):
    mapping = json.loads((root / "source_ids.json").read_bytes())
    ids = manifest[group]
    require(mapping == {"partition": group, "stats_from": "train", "source_ids": ids,
                        "manifest_sha256": digest(folder / "manifest.json")}, "wrong export")
    meta = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    parquet = pq.ParquetFile(root / "data/chunk-000/file-000.parquet")
    require(len(meta) == parquet.num_row_groups == len(ids), "bad v3 index")
    offset = 0
    for local, original in enumerate(ids):
        row = manifest["episodes"][original]
        source = read_arrays(folder / "inputs", row)
        n = row["frames"]
        info = meta[local]
        require(info["episode_index"] == local and info["length"] == n and info["tasks"] == [TASK]
                and info["dataset_from_index"] == offset and info["dataset_to_index"] == offset+n,
                f"{original}: incorrect metadata")
        table = parquet.read_row_group(local, use_threads=False)
        for key in FEATURES:
            values = table[key].combine_chunks().values.to_numpy().reshape(n, 6)
            np.testing.assert_array_equal(values, source[key])
        require(np.array_equal(table["index"].to_numpy(), np.arange(offset, offset+n))
                and np.array_equal(table["frame_index"].to_numpy(), np.arange(n))
                and np.all(table["episode_index"].to_numpy() == local)
                and np.all(table["task_index"].to_numpy() == 0)
                and np.allclose(table["timestamp"].to_numpy(), np.arange(n)/30, rtol=0, atol=1e-6),
                f"{original}: bad frame ordering")
        offset += n
    print(group, "v3 verified frames", offset, flush=True)
    return meta


def rgb(path, start, count):
    with av.open(str(path)) as clip:
        frames = []
        stream = clip.streams.video[0]
        stream.thread_count = 1
        clip.seek(int(start/30/stream.time_base), stream=stream)
        for frame in clip.decode(stream):
            tick = frame.pts * frame.time_base * 30
            if tick < start:
                continue
            require(tick == start + len(frames), f"{path}: wrong PTS")
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == count:
                break
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div_(255)


def check(folder, group, backend):
    root = folder / "lerobot" / group
    manifest = json.loads((folder / "manifest.json").read_bytes())
    switches = json.loads((folder / "index.json").read_bytes())["events_close_release"]
    ids = manifest[group]
    if "protocol" in manifest:
        verify_protocol(manifest)
    meta = verify_tables(root, folder, manifest, group)
    cameras = ["observation.images." + cam for cam in CAMERAS]
    profiles = {"0.4.4": [(50, 1)], "0.7.0": [(7, 1), (7, 8)]}
    for horizon, context in profiles[version("lerobot")]:
        delta = {"action": [t/30 for t in range(horizon)]}
        if version("lerobot") == "0.7.0":
            delta.update({k: [t/30 for t in range(context)] for k in [*cameras, "observation.state"]})
        ds = LeRobotDataset(f"local/blue-{group}", root=root, video_backend=backend, delta_timestamps=delta)
        require(len(ds) == meta[-1]["dataset_to_index"] and ds.num_episodes == len(ids)
                and ds.fps == 30 and list(ds.meta.camera_keys) == cameras, "reader mismatch")
        for key in FEATURES:
            require(ds.meta.features[key]["names"] == JOINTS, "joint order mismatch")
            for name, value in manifest["stats"][key].items():
                np.testing.assert_array_equal(ds.meta.stats[key][name], value)
        for local, original in enumerate(ids):
            for key, cam in zip(cameras, CAMERAS, strict=True):
                path = root / ds.meta.get_video_file_path(local, key)
                expected = folder / "inputs" / f"videos/{original:04d}/{cam}.mp4"
                require(path.samefile(expected), f"wrong camera or episode: {path}")
        samples = probes(ids) if group == "train" else [ids[0], ids[-1]]
        for original in samples:
            local = ids.index(original)
            row = manifest["episodes"][original]
            source = read_arrays(folder / "inputs", row)
            close, release = switches[original]
            for t in (0, close-3, release-3, row["frames"]-max(context, horizon)):
                item = ds[meta[local]["dataset_from_index"] + t]
                require(item["task"] == TASK and int(item["frame_index"]) == t
                        and int(item["episode_index"]) == local and not item["action_is_pad"].any(),
                        f"bad native sample: {original}/{t}")
                np.testing.assert_array_equal(item["action"], source["action"][t:t+horizon])
                np.testing.assert_array_equal(item["observation.state"].reshape(context, 6),
                                              source["observation.state"][t:t+context])
                for key, cam in zip(cameras, CAMERAS, strict=True):
                    path = folder / "inputs" / row["videos"][cam]["path"]
                    expected = rgb(path, t, context)
                    torch.testing.assert_close(item[key].reshape_as(expected), expected, atol=1e-6, rtol=0)
            last = ds[meta[local]["dataset_to_index"] - 1]
            require(last["action_is_pad"].tolist() == [False] + [True]*(horizon-1), "tail mask")
            np.testing.assert_array_equal(last["action"][-1], source["action"][-1])
        print(version("lerobot"), group, backend, "H", horizon, "T", context, "OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--backend", choices=("torchcodec", "pyav"), default="pyav")
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest = json.loads((args.folder / "manifest.json").read_bytes())
    for partition in (PARTS if "protocol" in manifest else ("train", "val")):
        check(args.folder.resolve(), partition, args.backend)
