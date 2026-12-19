"""Paired 20 s / 30 s diagnostics for the shared SO-101 Isaac bridge."""

from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
import shutil
import tempfile


ORIGINAL = "95da78fc3967b69078e2e9568ad6de5dad6e27f70b8cee7bd2548398f4aa3d97"
SUFFIX = "/prompt32/diagnostic_900"


def build_rollout(source, label):
    """Keep the original stop at 60 stable frames so both windows are observable."""
    if not label.startswith("pi05/sim_expert/step_") or not label.endswith(SUFFIX):
        raise ValueError("Unexpected diagnostic label")
    loop = "        for i in range(600):"
    stable = "            stable = stable+1 if metrics['valid'] and gap>=.05 and peak>=.035 else 0"
    if source.count(loop) != 1 or source.count(stable) != 1:
        raise ValueError("Unexpected Isaac rollout implementation")
    updated = source.replace(loop, f"""        extended = c.request.get('policy_eval') == {label!r}
        for i in range(900 if extended else 600):""")
    updated = updated.replace(stable, """            if extended:
                corners = box_corners(pose, c.cube_dims)
                local = (corners - c.paper[:3, 3]) @ c.paper[:3, :3]
                margin = np.min(np.asarray(c.paper_dims)[:2] / 2 - np.abs(local[:, :2]))
                trace[-1].update(placement_valid=bool(metrics['valid']), margin_m=float(margin),
                                 support_error_m=float(metrics['support_error_m']))
""" + stable)
    compile(updated, "policy_rollout.py", "exec")
    return updated


@contextmanager
def extended_rollout(mail, label, output):
    """Caller owns recovery-eval.lock throughout. Restore the exact original inode."""
    path = mail.parent / "policy_rollout.py"
    original = path.read_bytes()
    if path.is_symlink() or hashlib.sha256(original).hexdigest() != ORIGINAL:
        raise RuntimeError("Shared runner changed, refusing to replace it")
    updated = build_rollout(original.decode(), label).encode()
    backup = output / "original_policy_rollout.py"
    # This directory and the shared script live on the same filesystem.
    backup.hardlink_to(path)
    try:
        with tempfile.NamedTemporaryFile(dir=output, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(updated)
        shutil.copymode(path, temp)
        if not path.samefile(backup) or path.read_bytes() != original:
            raise RuntimeError("Concurrent change to shared runner")
        temp.replace(path)
        try:
            print("Extended rollout active for", label, flush=True)
            yield
        finally:
            if path.read_bytes() != updated:
                raise RuntimeError(f"Runner changed externally. Original preserved at {backup}")
            os.replace(backup, path)
            print("Shared rollout restored", hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    finally:
        if backup.exists() and path.samefile(backup):
            backup.unlink()


def first_success(trace, base_z, frames, limit):
    """Use the bridge's pose, lift and withdrawal checks at both window lengths."""
    count = 0
    peak = 0.0
    for i, point in enumerate(trace[:limit]):
        peak = max(peak, point["cube"][2] - base_z)
        valid = point["placement_valid"] and point["gap"] >= .05 and peak >= .035
        count = count + 1 if valid else 0
        if count >= frames and all(math.dist(x["cube"], point["cube"]) < .003
                                   for x in trace[i + 1 - frames:i + 1]):
            return i + 1
    return None


def score_trial(row, trace):
    if len(trace) != row["steps"] or not 0 < len(trace) <= 900:
        raise ValueError("Invalid trace length")
    if row["stop_reason"] == "time_limit" and len(trace) != 900:
        raise ValueError("Incorrect time limit")
    base_z = row["layout"]["cube"][2][3]
    hits = {f"{seconds}s_{window}s": first_success(trace, base_z, window * 30, seconds * 30)
            for seconds in (20, 30) for window in (1, 2)}
    if bool(hits["30s_2s"]) != row["success"]:
        raise ValueError("Bridge and replay disagree")
    return {**row, "bridge_success_2s": row["success"], "first_success_frame": hits,
            "success": hits["30s_1s"] is not None}
