"""Run bookkeeping and conservative, validation-only stopping rule."""
from collections import Counter
import json
import math
import time

from blue_dataset import require

PATIENCE = 3
MIN_RISE = 0.03
WARMUP = 200
RULE = "matched-panel-3pct-3epochs-v1"


def rank(metrics):
    return (metrics["release_hits"], metrics["close_hits"], -metrics["release_gripper_mae"],
            -metrics["phase_joint_mae"])


def stop_evidence(history):
    """Require a widening generalization gap, not just a flat validation curve."""
    best = min(history, key=lambda x: x["val_loss"])
    last = history[-PATIENCE:]
    evidence = Counter()
    for row in last:
        evidence["val_rise"] += int(row["val_loss"] > best["val_loss"] * (1 + MIN_RISE))
        evidence["train_lower"] += int(row["train_probe_loss"] < best["train_probe_loss"])
        evidence["task_worse"] += int(rank(row["validation"]) < rank(best["validation"]))
    # The task metrics are independent corroboration. A double-digit increase in
    # loss over three validations is also strong evidence even if hits saturate.
    stop = (evidence["val_rise"] == PATIENCE and evidence["train_lower"] >= 2
            and (evidence["task_worse"] >= 2 or all(r["val_loss"] > 1.10*best["val_loss"] for r in last)))
    return {"reference_epoch": best["epoch"], **dict(evidence), "stop": bool(stop)}


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def append(path, row):
    with path.open("a") as out:
        out.write(json.dumps(row, allow_nan=False) + "\n")


def log(path, step, epoch, metrics):
    require(all(math.isfinite(x) for x in metrics.values()), "invalid metric")
    row = {"step": step, "epoch": epoch, "timestamp": time.time_ns() // 1000000, "metrics": metrics}
    append(path / "metrics.jsonl", row)
    print(json.dumps(row), flush=True)
