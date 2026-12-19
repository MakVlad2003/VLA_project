"""Cross-check blue SO-101 actions, source Parquet and recorded object poses."""

import argparse
from collections import defaultdict
import io
import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from blue_dataset import (CAMERAS, FEATURES, JOINTS, SPLIT, SPLIT_SHA, check_identity, digest,
                          events, read_arrays, require)
from pi05.sim_dataset import TASK as OLD_TASK, training_stats


def edge_clearance(cube, target):
    """Minimum inward XY margin of the eight 40 mm cube corners on an 80 mm target, in mm."""
    corners = np.array(list(itertools.product([-.02, .02], repeat=3)))
    world = corners @ cube[:, :3, :3].transpose(0, 2, 1) + cube[:, None, :3, 3]
    local = (world - target[:3, 3]) @ target[:3, :3]
    return 40 - 1000 * np.abs(local[:, :, :2]).max(axis=(1, 2))


def physical(root, i, row, values):
    n = row["frames"]
    with np.load(io.BytesIO((root / "playback" / f"{i}.npz").read_bytes()),
                 allow_pickle=False) as history:
        q, cube, target, ticks = (history[k] for k in ("q", "cube", "paper", "t"))
    require(q.shape == (n, 6) and cube.shape == (n, 4, 4) and target.shape == (4, 4)
            and ticks.shape == (n,) and all(np.isfinite(v).all() for v in (q, cube, target, ticks)),
            f"{i}: bad playback")
    require(np.max(np.abs(np.diff(ticks) - 1/30)) < 1e-6, f"{i}: playback time")
    rotations = np.concatenate((cube, target[None]))[:, :3, :3]
    require(np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            and np.allclose(np.linalg.det(rotations), 1, atol=1e-4), f"{i}: invalid rotation")
    q = np.rad2deg(q)
    exported = q.copy()
    exported[:, 5] = 20.5645160675 + (q[:, 5] - 21.91527923) * .764448924731
    error = np.max(np.abs(exported - values["observation.state"]))
    require(error < 1e-4, f"{i}: playback joint mismatch {error}")
    pos = cube[:, :3, 3] * 1000
    center = target[:2, 3] * 1000
    action = values["action"]
    close, release = events(action)
    opened = np.flatnonzero(q[release:, 5] > 30)
    before = np.linalg.norm(pos[:, :2] - center, axis=1)
    lift = pos[:, 2] - pos[0, 2]
    margin = edge_clearance(cube, target)
    tail = pos[-61:]
    # Stability is a geometric proxy. There is no contact force in these replay files.
    return dict(
        close=close, release=release, release_fraction=release/n,
        open_delay=None if not len(opened) else int(opened[0]),
        home_error_deg=np.max(np.abs(q[0] - [3, -87, 68, 73, -84, 2])),
        state_error=error, max_lift_mm=lift.max(), peak_frame=int(lift.argmax()),
        carried_mm=lift[close:release].max(), open_angle_deg=q[-1, 5],
        cube_xy_residual_mm=np.linalg.norm(pos[0, :2] - row["cube"]),
        target_xy_residual_mm=np.linalg.norm(center - row["target"]),
        release_distance_mm=before[release], release_height_mm=lift[release],
        final_distance_mm=before[-1], margin_2s_mm=margin[-61:].min(),
        margin_1s_mm=margin[-31:].min(), final_margin_mm=margin[-1],
        drift_2s_mm=np.max(np.linalg.norm(tail-tail[-1], axis=1)),
        height_2s_mm=np.max(np.abs(lift[-61:])), cube_jump_mm=np.linalg.norm(np.diff(pos,axis=0),axis=1).max(),
        action_step_deg=np.abs(np.diff(action[:, :5],axis=0)).max(),
        state_step_deg=np.abs(np.diff(q[:, :5],axis=0)).max(),
        gripper_step=np.abs(np.diff(action[:, 5])).max(),
        post_release_frames=n-release-1,
    )


def source_group(folder, entries, samples):
    info = json.loads((folder / "meta/info.json").read_bytes())
    require(info["fps"] == 30 and all(info["features"][k]["names"] == JOINTS for k in FEATURES),
            f"{folder}: units or joint order")
    index = pq.read_table(folder / "meta/episodes/chunk-000/file-000.parquet", use_threads=False)
    rows = {r["episode_index"]: r for r in index.to_pylist()}
    table = pq.read_table(folder / "data/chunk-000/file-000.parquet", use_threads=False)
    timing = {}
    for i, episode, n in entries:
        meta = rows[episode]
        start, end = meta["dataset_from_index"], meta["dataset_to_index"]
        require(meta["length"] == end-start == n and meta["tasks"] == [OLD_TASK], f"{i}: old metadata")
        block = table.slice(start, n)
        require(np.array_equal(block["index"].to_numpy(), np.arange(start, end))
                and np.array_equal(block["frame_index"].to_numpy(), np.arange(n))
                and np.all(block["episode_index"].to_numpy() == episode)
                and np.all(block["task_index"].to_numpy() == 0)
                and np.allclose(block["timestamp"].to_numpy(), np.arange(n)/30, rtol=0, atol=.001),
                f"{i}: Parquet indexing")
        for key in FEATURES:
            original = np.asarray(block[key].to_pylist(), dtype=np.float32)
            require(np.array_equal(original, samples[i][key]), f"{i}: source mismatch {key}")
        for camera in CAMERAS:
            prefix = f"videos/observation.images.{camera}/"
            duration = meta[prefix+"to_timestamp"] - meta[prefix+"from_timestamp"]
            if abs(duration * 30 - n) > .3:
                timing.setdefault(str(i), []).append([camera, round(duration * 30 - n, 3)])
    return timing


def audit(root, exports):
    require(digest(SPLIT) == SPLIT_SHA, "reference split changed")
    split = json.loads(SPLIT.read_bytes())
    source = json.loads((root / "sources.json").read_bytes())["episodes"]
    pub = json.loads((root / "sim/split.json").read_bytes())["episodes"]
    groups = defaultdict(list)
    samples, records = {}, []
    for i, (row, old, scene) in enumerate(zip(source, split["episodes"], pub, strict=True)):
        check_identity(i, row, old)
        groups[old["source"]].append((i, old["episode"], old["frames"]))
        samples[i] = read_arrays(root, row)
        records.append(dict(i=i, n=row["frames"], age_ms=row["max_trace_age_ms"],
                            **physical(root, i, scene, samples[i])))
        if (i+1) % 100 == 0:
            print("playback", i+1, flush=True)
    timing = {}
    for name, items in groups.items():
        timing.update(source_group(exports / name, items, samples))
    require(timing == split["excluded_timing_mismatches"], f"changed source timing: {timing}")
    return {"episodes": records, "source_groups": len(groups), "old_timing": timing,
            "stats": training_stats(samples, split["train"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("exports", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.exports)
    with args.report.open("x") as stream:
        json.dump(result, stream, allow_nan=False, default=lambda x: x.item())
    print("verified source groups", result["source_groups"], flush=True)
