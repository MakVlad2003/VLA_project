"""Decode all SO-101 blue clips independently. Keep per-frame QC, never training images."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import time

import av
import numpy as np

from blue_dataset import CAMERAS, check_video, digest, read_arrays, require
from pi05.trajectory_metrics import events

SIZE = {"front": (768, 600), "wrist": (640, 480)}


def blue_mask(frame):
    rgb = frame.to_ndarray(format="rgb24")[::4, ::4].astype(np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    return (b-r > 65) & (b-g > 45) & (b > 95) & (r < 110)


def clip(path, expected, camera, n, indices):
    content = path.read_bytes()
    checksum = hashlib.sha256(content).hexdigest()
    if expected is not None:
        require(checksum == expected, f"{path}: SHA-256")
    width, height = SIZE[camera]
    # Sample luma on the same regular pixel grid on every frame, before RGB conversion.
    luma = np.empty((n, height // 8, width // 8), dtype=np.uint8)
    colors = {}
    count = 0
    with av.open(io.BytesIO(content)) as video:
        require(len(video.streams.video) == 1, f"{path}: video count")
        stream = video.streams.video[0]
        stream.thread_count = 1
        require(stream.average_rate == 30 and stream.frames == n, f"{path}: rate/frames")
        for t, frame in enumerate(video.decode(stream)):
            require(t < n and frame.pts * frame.time_base * 30 == t, f"{path}: timestamp {t}")
            require(not frame.is_corrupt and frame.format.name == "yuv420p"
                    and (frame.width, frame.height) == (width, height), f"{path}: format {t}")
            plane = frame.planes[0]
            y = np.ndarray((height, width), dtype=np.uint8, buffer=plane, strides=(plane.line_size, 1))
            luma[t] = y[4::8, 4::8]
            if t in indices:
                py, px = np.nonzero(blue_mask(frame))
                colors[t] = [len(px) * 16, float(px.mean() * 4) if px.size else None,
                             float(py.mean() * 4) if py.size else None]
            count += 1
    require(count == n, f"{path}: short video")
    flat = luma.reshape(n, -1)
    delta = np.diff(flat.astype(np.int16), axis=0)
    return {
        "sha256": checksum, "bytes": len(content), "frames": count, "blue": colors,
        "luma_mean_minmax": [float(f(flat.mean(axis=1))) for f in (np.min, np.max)],
        "std_min": float(flat.std(axis=1).min()),
        "motion": np.abs(delta).mean(axis=1).round(4).tolist(),
        "identical": np.flatnonzero(~delta.any(axis=1)).tolist(),
    }


def scan(root, source, pub):
    i = source["i"]
    n = source["frames"]
    close, release = events(read_arrays(root, source)["action"])
    ticks = {0, close - 10, close, close + 15, (close + release) // 2,
             release - 15, release, release + 15, n - 1}
    capture = json.loads((root / "videos" / f"{i:04d}" / "complete.json").read_bytes())
    require(all(capture["appearance"][k] == v for k, v in source["appearance"].items()),
            f"{i}: appearance mismatch")
    paths = check_video(root, source, pub, False)
    result = {"i": i, "method": capture.get("method", "original")}
    for camera in CAMERAS:
        rec = paths[camera]
        result[camera] = clip(root / rec["path"], rec["sha256"], camera, n, ticks)
    return result


def original(root, row):
    """Use the per-attempt Isaac MP4s, not re-encoded LeRobot video segments."""
    i, n = row["i"], row["frames"]
    folder = root / row["run"]
    stem = f"episode_{row['episode']:04d}"
    rec = json.loads((folder / f"{stem}.json").read_bytes())
    require((rec["run_id"], rec["episode"], rec["seed"]) == (row["run"], row["episode"], row["seed"]),
            f"{i}: source ID")
    video = rec["video"]
    require(video["frames"] == n and video["fps"] == 30 and video["queue_dropped"] == 0,
            f"{i}: source frame count")
    require(video["timestamps"] == f"{stem}_video_frames.jsonl", f"{i}: timestamps path")
    stamps = (folder / video["timestamps"]).read_bytes().splitlines()
    t = np.array([json.loads(line)["simulation_time"] for line in stamps])
    require(len(t) == n and np.max(np.abs(np.diff(t) - 1/30)) < .001, f"{i}: simulation clock")
    require(np.allclose(rec["napkin_dims_m"][:2], [.08, .08]), f"{i}: target size")
    tcp, cube = (np.array(rec[key])[:3, 3] for key in ("tcp_end", "cube_end"))
    flags = [rec["success"], rec["grasp_verified"], rec["collision_checked"],
             rec["placement"]["valid"], rec["placement"]["footprint_inside"],
             not rec["physical_attachment"], rec["last_phase"] == "VERIFY_PLACEMENT"]
    times = {event["event"]: event["simulation_time"] for event in rec["events"]
             if event["event"] in ("GRIPPER_CLOSING", "GRIPPER_OPENING", "OPEN_OBSERVED",
                                   "GRASP_VERIFIED", "EPISODE_SUCCESS")}
    result = {"i": i, "success": all(flags), "gap_mm": 1000 * float(np.linalg.norm(tcp - cube)),
              "events": {key: round((x - t[0]) * 30, 2) for key, x in times.items()},
              "slip_mm": rec["max_relative_slip_m"] * 1000}
    for camera, key in zip(CAMERAS, ("overhead", "wrist"), strict=True):
        result[camera] = clip(folder / f"{stem}_{key}.mp4", None, camera, n, set())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--original", type=Path, help="Audit corresponding original cuRobo clips instead")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    root = args.root
    source = json.loads((root / "sources.json").read_bytes())
    published = json.loads((root / "sim/split.json").read_bytes())
    require(len(source["episodes"]) == len(published["episodes"]) == 1000, "source count")
    start = time.monotonic()
    with args.report.open("x") as output, ThreadPoolExecutor(args.workers) as pool:
        print("split", digest(root / "sim/split.json"), flush=True)
        def episode(i):
            if args.original is not None:
                return original(args.original, source["episodes"][i])
            return scan(root, source["episodes"][i], published["episodes"][i])

        frames = 0
        for count, result in enumerate(pool.map(episode, range(1000)), start=1):
            output.write(json.dumps(result, allow_nan=False) + "\n")
            frames += result["front"]["frames"]
            if count == 1 or count % 25 == 0:
                output.flush()
                elapsed = time.monotonic() - start
                print(f"{count}/1000, {frames} paired frames, {elapsed:.0f}s, "
                      f"ETA {elapsed * (1000 / count - 1):.0f}s", flush=True)
        require(frames == 445538, "paired frame count")


if __name__ == "__main__":
    main()
