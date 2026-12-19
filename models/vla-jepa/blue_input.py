"""Read a verified SO-101 episode for VLA-JEPA. No padding or cross-episode windows."""

import hashlib
import io
import json
import sys
from pathlib import Path

import av
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code/blue"))
import blue_dataset as blue
from blue_protocol import verify_protocol
from pi05.sim_dataset import require, training_stats


IMAGES = ("observation.images.exterior_1_left", "observation.images.exterior_2_left")
SIZES = {"front": (768, 600), "wrist": (640, 480)}


def get_inputs(root, manifest, episode):
    """Allow a checked train sample before publication only for the CPU probe."""
    if manifest:
        published = json.loads(manifest.read_bytes())
        require(published["render"] == blue.RENDER and published["task"] == blue.TASK
                and published["blue_split_sha256"] == blue.digest(root / "sim/split.json")
                and published["sources_sha256"] == blue.digest(root / "sources.json")
                and published["joints"] == blue.JOINTS and published["fps"] == 30
                and published["cameras"] == list(blue.CAMERAS), "unexpected training manifest")
        verify_protocol(published)
        require(episode in published["train"], "probe must use a training episode")
        row = published["episodes"][episode]
        require(row["i"] == episode, "episode order mismatch")
        return row, blue.read_arrays(root, row), published["stats"]

    require(blue.digest(blue.SPLIT) == blue.SPLIT_SHA, "reference split changed")
    split = json.loads(blue.SPLIT.read_bytes())
    require(episode in split["train"], "preview must use a training episode")
    rows = json.loads((root / "sources.json").read_bytes())["episodes"]
    progress = json.loads((root / "progress.json").read_bytes())
    require(episode < progress["verified"], "render not ready for preview")
    samples = {}
    for i in split["train"]:
        row, expected = rows[i], split["episodes"][i]
        blue.check_identity(i, row, expected)
        samples[i] = blue.read_arrays(root, row)
    row = rows[episode]
    row["videos"] = blue.check_video(root, row, None, False)
    return row, samples[episode], training_stats(samples, split["train"])


def read_clip(root, row, camera, start, count):
    """Verify one short MP4 in memory, then decode the requested RGB frames."""
    entry = row["videos"][camera]
    relative = f"videos/{row['i']:04d}/{camera}.mp4"
    require(entry["path"] == relative, "unexpected camera path or episode")
    data = (root / relative).read_bytes()
    require(hashlib.sha256(data).hexdigest() == entry["sha256"], f"{camera} SHA-256 mismatch")
    frames = []
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        require((stream.width, stream.height) == SIZES[camera] and stream.average_rate == 30,
                f"unexpected {camera} geometry or fps")
        container.seek(int(start / 30 / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            tick = frame.pts * frame.time_base * 30
            if tick < start:
                continue
            require(tick == start + len(frames), f"{camera} nonconsecutive PTS")
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == count:
                break
    require(len(frames) == count, "short clip")
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div_(255)


def window(root, row, arrays, start, world_model):
    """Return one batched training example. Only frame zero is used for control."""
    count = 8 if world_model else 1
    require(0 <= start and start + max(7, count) <= row["frames"], "window outside episode")
    batch = {
        "observation.state": torch.from_numpy(arrays["observation.state"][start:start + 1]),
        "action": torch.from_numpy(arrays["action"][None, start:start + 7]),
        "task": [blue.TASK],
    }
    for key, camera in zip(IMAGES, blue.CAMERAS, strict=True):
        images = read_clip(root, row, camera, start, count)
        batch[key] = images.unsqueeze(0) if world_model else images
    return batch
