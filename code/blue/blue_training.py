"""SO-101 blue windows for PyTorch DataLoader. Inputs are absolute, unnormalized commands."""

from bisect import bisect_right
import hashlib
import io
from itertools import accumulate, islice
import json
from pathlib import Path

import av
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from blue_dataset import CAMERAS, JOINTS, RENDER, SPLIT_SHA, TASK, digest, read_arrays, require
from blue_protocol import PARTS, SPAN, WINDOWS, verify_protocol
from pi05.sim_dataset import CAMERAS as PI_CAMERAS, make_video_loader
from pi05.sim_sampling import episode_balanced_windows


JEPA_CAMERAS = ("observation.images.exterior_1_left", "observation.images.exterior_2_left")
# (action horizon, visual frames). Only the world-model objective uses frames after t.
PROFILES = {"smolvla": (50, 1), "pi05": (50, 1), "jepa": (7, 1), "jepa-wm": (7, 8)}


def checked_video(root, row, camera):
    entry = row["videos"][camera]
    relative = f"videos/{row['i']:04d}/{camera}.mp4"
    require(entry["path"] == relative, "unexpected camera path or episode")
    data = (root / relative).read_bytes()
    require(hashlib.sha256(data).hexdigest() == entry["sha256"], f"{relative}: SHA-256 mismatch")
    return data


def jepa_frames(data, n):
    # LeRobot's ImagePrepProcessorStep uses area interpolation on RGB floats.
    # Cache one resized episode per worker, without a second 8-bit quantization.
    result = torch.empty((n, 3, 224, 224), dtype=torch.float32)
    count = 0
    frames = []
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for t, frame in enumerate(container.decode(stream)):
            require(t < n and frame.pts * frame.time_base * 30 == t, "unexpected video timestamp")
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == 16 or t == n-1:
                images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div_(255)
                result[count:t+1] = F.interpolate(images, (224, 224), mode="area")
                count = t + 1
                frames.clear()
    require(count == n, "incomplete video")
    return result


def smol_frames(data, n, height):
    """Use the SO-101 recording geometry from the SmolVLA pilot before model-side padding."""
    import cv2

    cv2.setNumThreads(1)
    result = np.empty((n, height, 512, 3), dtype=np.uint8)
    count = 0
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for t, frame in enumerate(container.decode(stream)):
            require(t < n and frame.pts * frame.time_base * 30 == t, "bad SmolVLA timestamp")
            require(frame.height * 512 == height * frame.width, "camera aspect ratio changed")
            result[t] = cv2.resize(frame.to_ndarray(format="rgb24"), (512, height), interpolation=cv2.INTER_AREA)
            count += 1
    require(count == n, "short SmolVLA clip")
    return torch.from_numpy(result).permute(0, 3, 1, 2)


def episode_data(root, row, profile):
    arrays = read_arrays(root, row)
    streams = {camera: checked_video(root, row, camera) for camera in CAMERAS}
    if profile == "smolvla":
        for key, cam, height in zip(PI_CAMERAS, CAMERAS, (400, 384), strict=True):
            arrays[key] = smol_frames(streams[cam], row["frames"], height)
    elif profile == "pi05":
        arrays["video_segments"] = {key: (camera, 0) for key, camera in zip(PI_CAMERAS, CAMERAS, strict=True)}
        make_video_loader(lambda camera, limit: streams[camera])(arrays)
        for key in PI_CAMERAS:
            arrays[key] = torch.from_numpy(arrays[key]).permute(0, 3, 1, 2)
    else:
        for key, camera in zip(JEPA_CAMERAS, CAMERAS, strict=True):
            arrays[key] = jepa_frames(streams[camera], row["frames"])
    return arrays


class BlueWindows(Dataset):
    """Use with the matching LeRobot processors. Each instance has one fixed partition."""

    def __init__(self, path, profile, partition="train", *, observations_only=False):
        require(profile in PROFILES and partition in PARTS, "invalid profile or split")
        path = Path(path)
        self.root = path / "inputs"
        index = json.loads((path / "index.json").read_bytes())
        require(index["manifest_sha256"] == digest(path / "manifest.json"), "unexpected training manifest")
        self.switches = index["events_close_release"]
        manifest = json.loads((path / "manifest.json").read_bytes())
        self.shared = "protocol" in manifest
        if self.shared:
            verify_protocol(manifest)
            require(index["split_sha256"] == manifest["split_sha256"] == digest(path / "split.json"),
                    "wrong release split")
        else:
            require(manifest["split_sha256"] == SPLIT_SHA and partition != "test", "wrong archive split")
        require(manifest["render"] == RENDER
                and manifest["task"] == TASK and manifest["target_color"] == "blue"
                and manifest["joints"] == JOINTS and manifest["cameras"] == list(CAMERAS)
                and manifest["fps"] == 30 and manifest["visual_delay_frames"] == 1
                and manifest["blue_split_sha256"] == digest(self.root / "sim/split.json")
                and manifest["sources_sha256"] == digest(self.root / "sources.json"), "manifest mismatch")
        self.observations_only = observations_only
        self.profile = profile
        self.partition = partition
        self.horizon, self.context = PROFILES[profile]
        # A common valid start has to fit even the longest policy's action chunk.
        self.span = SPAN if self.shared else max(self.horizon, self.context)
        require(self.span >= max(self.horizon, self.context), "profile exceeds shared span")
        if self.observations_only:
            self.span = self.context = 1
        self.stats = manifest["stats"]
        self.ids = tuple(manifest[partition])
        self.rows = {i: manifest["episodes"][i] for i in self.ids}
        require(len(self.ids) == len(self.rows) and all(i == r["i"] and r["frames"] >= self.span
                for i, r in self.rows.items()), "bad episode metadata")
        self.ends = tuple(accumulate(r["frames"] - self.span + 1 for r in self.rows.values()))
        self._active = None
        self._data = None

    def __len__(self):
        return self.ends[-1]

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        k = bisect_right(self.ends, index)
        return self.ids[k], index - (self.ends[k-1] if k else 0)

    def coverage(self, epoch=0, seed=61400, anchor_events=False):
        """One deterministic pass. Use as sampler, recreate each epoch. No global frame shuffle."""
        require(not self.observations_only and self.partition == "train" and epoch >= 0, "coverage requires the training partition")
        meta = {i: {"frames": r["frames"], "source": "so101_sim_" + r["run"]}
                for i, r in self.rows.items()}
        order = episode_balanced_windows(meta, self.ids, self.span, seed + epoch, WINDOWS)
        schedule = list(islice(order, WINDOWS * len(self.ids)))
        if anchor_events:
            # One start per temporal stratum. Keep the budget, put the event at
            # offset 3 in its own stratum. Never change a command or timestamp.
            for k, (i, start) in enumerate(schedule):
                available = self.rows[i]["frames"] - self.span + 1
                edges = np.linspace(0, available, WINDOWS + 1, dtype=int)
                s = bisect_right(edges, start) - 1
                for event in self.switches[i]:
                    if edges[s] <= event-3 < edges[s+1]:
                        schedule[k] = (i, event-3)
        return schedule

    def native_order(self, epoch=0, seed=61400, anchor_events=False):
        """Map shared source windows to the absolute frame indices of lerobot/train."""
        require(self.shared and self.partition == "train", "expected team training data")
        origin = json.loads((self.root.parent / "lerobot/train/source_ids.json").read_bytes())
        require(tuple(origin["source_ids"]) == self.ids and origin["partition"] == "train"
                and origin["manifest_sha256"] == digest(self.root.parent / "manifest.json"),
                "native data ordering mismatch")
        offsets = {}
        offset = 0
        for i in self.ids:
            offsets[i] = offset
            offset += self.rows[i]["frames"]
        return [offsets[i] + t for i, t in self.coverage(epoch, seed, anchor_events)]

    def __getitem__(self, index):
        i, t = index if isinstance(index, tuple) else self.locate(index)
        if i not in self.rows or not 0 <= t <= self.rows[i]["frames"] - self.span:
            raise IndexError((i, t))
        if self._active != i:
            self._active, self._data = None, None
            self._data = episode_data(self.root, self.rows[i], self.profile)
            self._active = i
        values = self._data
        sample = {"episode_index": i, "frame_index": t, "task": TASK,
                  "observation.state": torch.from_numpy(values["observation.state"][t].copy())}
        if not self.observations_only:
            sample["action"] = torch.from_numpy(values["action"][t:t+self.horizon].copy())
        if self.profile in ("pi05", "smolvla"):
            for key in PI_CAMERAS:
                sample[key] = values[key][t].float().div_(255)
        else:
            for key in JEPA_CAMERAS:
                image = values[key][t] if self.context == 1 else values[key][t:t+self.context]
                sample[key] = image.clone()
        return sample
