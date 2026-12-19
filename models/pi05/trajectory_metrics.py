"""Offline sim validation. Never use target actions as policy inputs."""

import numpy as np


EXECUTE = 10
HORIZON = 50
THRESHOLD = 20.0  # Midway between the sim commands 1.09 (closed) and 39.39 (open).
RADIUS = 15
TOLERANCE = 3  # frames at 30 Hz
PHASES = ("approach", "close", "after_close", "carry", "release", "return")


def events(reference):
    """The expert opens from HOME, closes to pick, then opens to release."""
    changes = np.diff((reference[:, 5] > THRESHOLD).astype(int))
    switches = np.flatnonzero(changes)
    if changes[switches].tolist() != [1, -1, 1]:
        raise ValueError(f"Unexpected reference gripper changes at {switches + 1}")
    initial, close, release = switches + 1
    if not (initial < close - RADIUS and close + 45 < release - RADIUS and release + RADIUS < len(reference)):
        raise ValueError("Reference phases too short or overlapping")
    return int(close), int(release)


def windows(references):
    """Cover every target frame once. Score the last short block without padding."""
    near, other = [], []
    for episode, ref in references.items():
        switches = events(ref)
        for start in range(0, len(ref), EXECUTE):
            stop = min(start + EXECUTE, len(ref))
            priority = any(start < t + RADIUS and stop > t - RADIUS - 1 for t in switches)
            (near if priority else other).append((episode, start, stop))
    return near, other


def transition_scores(references, predictions):
    """Only count unambiguous switches of the correct sign in the 1 s neighborhood."""
    metrics = {}
    for idx, (name, direction) in enumerate((("close", -1), ("release", 1))):
        offsets = []
        for episode, ref in references.items():
            t = events(ref)[idx]
            segment = predictions[episode][t - RADIUS - 1:t + RADIUS, 5]
            if not np.isfinite(segment).all():
                raise ValueError(f"Missing predicted commands near {name} in episode {episode}")
            delta = np.diff((segment > THRESHOLD).astype(int))
            if np.count_nonzero(delta) == 1 and np.any(delta == direction):
                offsets.append(int(np.flatnonzero(delta)[0]) - RADIUS)
        hits = sum(abs(offset) <= TOLERANCE for offset in offsets)
        metrics[f"{name}_hits"] = hits
        metrics[f"{name}_hit_rate"] = hits / len(references)
        metrics[f"{name}_unambiguous"] = len(offsets)
        if offsets:
            metrics[f"{name}_matched_mae_frames"] = float(np.mean(np.abs(offsets)))
    return metrics


def score(references, predictions):
    if not references or set(references) != set(predictions):
        raise ValueError("Mismatched or empty episode set")
    errors, segments = [], []
    for episode, ref in references.items():
        pred = predictions[episode]
        if pred.shape != ref.shape or ref.shape[1] != 6 or not np.isfinite(pred).all() or not np.isfinite(ref).all():
            raise ValueError(f"Incomplete or invalid trajectory {episode}")
        close, release = events(ref)
        bounds = [close - RADIUS, close + RADIUS, close + 45, release - RADIUS, release + RADIUS]
        error = np.abs(pred.astype(np.float64) - ref)
        errors.append(error)
        segments.append([part.mean(axis=0) for part in np.split(error, bounds)])
    # Full MAE weights each frame equally. Phase scores give every episode equal weight.
    full = np.concatenate(errors).mean(axis=0)
    by_phase = np.mean(segments, axis=0)
    metrics = dict(episodes=len(errors), frames=sum(map(len, errors)),
                   joint_mae=float(full[:5].mean()), gripper_mae=float(full[5]),
                   phase_joint_mae=float(by_phase[:, :5].mean()),
                   phase_gripper_mae=float(by_phase[:, 5].mean()))
    for name, mae in zip(PHASES, by_phase, strict=True):
        metrics[f"{name}_joint_mae"] = float(mae[:5].mean())
        metrics[f"{name}_gripper_mae"] = float(mae[5])
    metrics.update(transition_scores(references, predictions))
    return metrics
