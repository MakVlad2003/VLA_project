"""Descriptive SO-101 tracking diagnostics on the 30 Hz sim_export episodes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
HZ = 30
MAX_LAG = 9
ACTION_ZERO = 1.0942760705947876
ACTION_SCALE = 0.9574915824915824


def degrees(x, kind):
    """Inverse of training_profile.encode_joints for night1000 only."""
    x = np.asarray(x, dtype=float).copy()
    if x.ndim != 2 or x.shape[1] != 6 or not np.isfinite(x).all():
        raise ValueError(f"{kind}: expected finite [T,6]")
    if ((x[:, 5] <= 0) | (x[:, 5] >= 100)).any():
        raise ValueError(f"{kind}: clipped gripper cannot be inverted unambiguously")
    if kind == "action":
        x[:, 5] = (x[:, 5] - ACTION_ZERO) / ACTION_SCALE
    elif kind == "state":
        x[:, 5] = (x[:, 5] - 20.564516067504883) / 0.7644489247311826 + 21.91527923
    else:
        raise ValueError(kind)
    return x


def load_episodes(folder, real):
    episodes = []
    with (folder / "manifest.csv").open(newline="") as stream:
        index = list(csv.DictReader(stream))
    if len({r["file"] for r in index}) != len(index):
        raise ValueError("Duplicate reference episode")
    for row in index:
        name = row["file"]
        if Path(name).name != name or not name.endswith(".npz"):
            raise ValueError(name)
        if real and not (real / name).exists():
            continue
        with np.load(folder / name, allow_pickle=False) as data:
            episode = {k: degrees(data[k], k) for k in ("action", "state")}
        n = int(row["frames"])
        if n < 2 * MAX_LAG + 4 or any(x.shape != (n, 6) for x in episode.values()):
            raise ValueError(f"{name}: length mismatch")
        if real:
            # One row per replay tick. Never infer a pair from equal lengths alone.
            with np.load(real / name, allow_pickle=False) as data:
                if int(data["sim_index"]) != int(row["sim_index"]):
                    raise ValueError(f"{name}: wrong source ID")
                t = data["time_s"]
                if t.shape != (n,) or not np.allclose(t - t[0], np.arange(n) / HZ, atol=.002, rtol=0):
                    raise ValueError(f"{name}: align actual timestamps before comparison")
                sent, q = data["sent_deg"], data["state_deg"]
                if sent.shape != (n, 6) or not np.allclose(sent, episode["action"], atol=.01, rtol=0):
                    raise ValueError(f"{name}: sent setpoints differ from demo")
                if q.shape != (n, 6) or not np.isfinite(q).all():
                    raise ValueError(f"{name}: invalid real response")
                episode["real"] = q.astype(float)
        episodes.append(episode)
    if not episodes:
        raise ValueError("No matching episodes")
    return episodes


def correlation(x, y):
    """Positive k means y follows x. Equal support for every signed lag."""
    a, b = np.diff(x), np.diff(y)
    a = a[MAX_LAG:-MAX_LAG]
    a = a - a.mean()
    ys = sliding_window_view(b, len(a))
    ys = ys - ys.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(ys, axis=1) * np.linalg.norm(a)
    if np.min(norms) < 1e-10:
        return None
    return ys @ a / norms


def tracking(pairs):
    curves = [c for x, y in pairs if (c := correlation(x, y)) is not None]
    result = {"moving_episodes": len(curves)}
    lag = None
    if curves:
        mean = np.mean(curves, axis=0)
        j = int(mean.argmax())
        result["peak_corr"] = float(mean[j])
        if 0 < j < len(mean) - 1 and mean[j] >= .2:
            lag = j - MAX_LAG
            result["lag_iqr"] = np.percentile(np.argmax(curves, axis=1) - MAX_LAG, [25, 75]).tolist()
    result.update(lag_frames=lag, lag_ms=None if lag is None else 1000 * lag / HZ)
    # Trim the same reference frames before and after alignment. No padding or wrap.
    for key, shift in (("raw", 0), ("aligned", lag)):
        if shift is None:
            continue
        errors = []
        for x, y in pairs:
            start, end = max(0, -(lag or 0)), len(x) - max(0, lag or 0)
            errors.append(y[start + shift:end + shift] - x[start:end])
        error = np.concatenate(errors)
        result[key] = {"mae_deg": float(np.abs(error).mean()), "rmse_deg": float(np.sqrt(np.mean(error**2)))}
    return result


def response(pairs):
    """Describe sustained commands and signed braking overshoot, including contact."""
    velocity, accel, bias, peaks, high = [], [], [], [], []
    for command, q in pairs:
        velocity.append(HZ * np.abs(np.diff(q)))
        accel.append(HZ**2 * np.abs(np.diff(q, n=2)))
        stable = np.ptp(sliding_window_view(command, 16), axis=1) <= .2
        # First 0.5 s of each plateau. Use the last five samples for the offset.
        for i in np.flatnonzero(stable & ~np.r_[False, stable[:-1]]):
            segment = q[i:i + 16]
            goal = np.median(command[i:i + 16])
            bias.append(np.mean(segment[-5:]) - goal)
            if i >= 4 and abs(goal - command[i - 4]) >= 3:
                direction = np.sign(goal - command[i - 4])
                peaks.append(max(0., np.max(direction * (segment - goal))))
            # Detrend the following stationary interval, skipping the initial transient.
            if i + 15 < len(stable) and stable[i:i + 16].all():
                v = q[i + 15:i + 31]
                t = np.arange(len(v)) - 7.5
                detrended = v - v.mean() - t * (t @ v) / (t @ t)
                f = np.fft.fftfreq(len(v), 1 / HZ)
                band = (abs(f) >= 6) & (abs(f) <= 14)
                high.append(np.linalg.norm(np.fft.fft(detrended)[band]) / len(v))
    result = {"holds": len(bias), "brakes": len(peaks), "quiet_windows": len(high)}
    for label, values in (("speed_deg_s", velocity), ("accel_deg_s2", accel)):
        result[label] = dict(zip(("p99", "max"), np.percentile(np.concatenate(values), [99, 100]).tolist()))
    for label, values in (("bias_deg", bias), ("overshoot_deg", peaks), ("hf_rms_deg", high)):
        result[label] = np.percentile(values, [50, 95]).tolist() if values else None
    return result


def release_times(episodes):
    """Time from release command to halfway between initial state and final target."""
    delays = []
    for episode in episodes:
        u, y = episode["action"][:, 5], episode["state"][:, 5]
        # Same threshold as trajectory_metrics.events, converted to Isaac degrees.
        opened = u > (20 - ACTION_ZERO) / ACTION_SCALE
        switches = np.flatnonzero(np.diff(opened.astype(int)) == 1)
        if len(switches) != 2:
            continue
        i = switches[-1] + 1
        if i < 5 or i + 16 > len(u):
            continue
        start, goal = np.median(y[i - 5:i]), np.median(u[i + 10:i + 16])
        hits = np.flatnonzero(y[i:i + 31] >= (goal + start) / 2)
        if goal > start and hits.size:
            delays.append(int(hits[0]))
    return {"count": len(delays),
            "p10_p50_p90_frames": np.percentile(delays, [10, 50, 90]).tolist() if delays else None}


def load_teleop(folder):
    """Archive of independent demonstrations, never matched to simulation by row number."""
    import pyarrow.parquet as pq

    meta = json.loads((folder / "meta/info.json").read_bytes())
    keys = ("action", "observation.state")
    expected = [name + ".pos" for name in JOINTS]
    if meta["fps"] != HZ or any(meta["features"][k]["names"] != expected for k in keys):
        raise ValueError("Unexpected teleoperation timebase or joint order")
    split = Path(__file__).resolve().parents[1] / "code/real_split.json"
    episodes = []
    for i in json.loads(split.read_bytes())["train"]:
        path = folder / "data" / f"episode_{i:06d}" / "steps.parquet"
        table = pq.read_table(path, columns=[*keys, "episode_index", "frame_index", "timestamp"],
                              use_threads=False)
        frames = np.arange(len(table))
        if (not np.all(table["episode_index"].to_numpy() == i)
                or not np.array_equal(table["frame_index"].to_numpy(), frames)
                or not np.allclose(table["timestamp"].to_numpy(), frames / HZ, rtol=0, atol=.0002)):
            raise ValueError(f"{i}: inconsistent episode clock")
        u, y = (np.array(table[k].to_pylist(), dtype=float) for k in keys)
        if any(a.shape != (len(table), 6) or not np.isfinite(a).all() for a in (u, y)):
            raise ValueError(f"{i}: invalid teleoperation signals")
        episodes.append({"action": u, "state": y})
    return episodes


def summarize(episodes, teleop=False):
    summary = {}
    for j, joint in enumerate(JOINTS):
        row = {}
        for a, b in (("action", "state"), ("action", "real"), ("state", "real")):
            if b in episodes[0]:
                row[a + "_to_" + b] = tracking([(e[a][:, j], e[b][:, j]) for e in episodes])
        for key in episodes[0]:
            row[key] = response([(e["action"][:, j], e[key][:, j]) for e in episodes])
        if teleop and joint == "gripper":
            # Two separate calibrations. Only the phase and single-stream derivatives are useful.
            lag = row["action_to_state"]
            row = {"action_to_state": {k: v for k, v in lag.items() if k not in ("raw", "aligned")},
                   "unit": "independent 0-100 scales"}
            for key in ("action", "state"):
                signal = [e[key][:, j] for e in episodes]
                measures = response(list(zip(signal, signal)))
                row[key] = {k.replace("_deg", "_units"): measures[k]
                            for k in ("speed_deg_s", "accel_deg_s2", "hf_rms_deg")}
        summary[joint] = row
    result = {"hz": HZ, "episodes": len(episodes), "frames": sum(len(e["action"]) for e in episodes),
              "paired_real": "real" in episodes[0], "joints": summary}
    if not teleop:
        result["sim_release_t50"] = release_times(episodes)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="sim_export or original data/real with --teleop")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--real", type=Path, help="Paired, calibrated NPZ replays at the same ticks")
    mode.add_argument("--teleop", action="store_true", help="Separate real-train statistics only")
    args = parser.parse_args()
    data = load_teleop(args.reference) if args.teleop else load_episodes(args.reference, args.real)
    print(json.dumps(summarize(data, args.teleop), indent=2, allow_nan=False))
