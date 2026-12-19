"""Append only v2 validation scalars to the existing coverage experiment."""

import fcntl
import json
import math
from pathlib import Path
import sys
import time

from comet_ml import APIExperiment


EXPERIMENT = "3533212c2fab4435bb62db7b95a99054"
OUT = Path("/results")
TIMING = {f"{event}_{suffix}" for event in ("close", "release")
          for suffix in ("hit_rate", "unambiguous", "matched_mae_frames")}
ERRORS = {"joint_mae", "gripper_mae", "phase_joint_mae", "phase_gripper_mae", "loss"}
ERRORS.update(f"{phase}_{field}_mae" for phase in ("approach", "close", "after_close", "carry", "release", "return")
              for field in ("gripper", "joint"))


def publish(experiment, files, confirmed=None):
    if confirmed is None:
        confirmed = {}
    wanted = {}
    for path in files:
        row = json.loads(path.read_text())
        step = row["step"]
        if step != int(path.stem.split("_")[1]):
            raise ValueError(f"Step mismatch: {path.name}")
        values = row.get("metrics", row)
        for key in sorted(values.keys() & (ERRORS | TIMING)):
            value = float(values[key])
            if not math.isfinite(value):
                raise ValueError(f"Invalid value: {key}")
            wanted[step, "val_v2_" + key] = value
    # Fetch only one short series at a time. Downloading the full training history
    # can time out even while the endpoint for individual series is working.
    existing = {}
    for pair, value in sorted(wanted.items(), key=lambda item: not item[0][1].endswith("_hit_rate")):
        step, name = pair
        if pair in confirmed:
            if not math.isclose(value, confirmed[pair], rel_tol=1e-5, abs_tol=1e-8):
                raise ValueError(f"Refusing to overwrite {name} at {step}")
            continue
        if name not in existing:
            existing[name] = {int(m["step"]): float(m["metricValue"])
                              for m in experiment.get_metrics(name) or [] if m.get("step") is not None}
        if step in existing[name]:
            if not math.isclose(value, existing[name][step], rel_tol=1e-5, abs_tol=1e-8):
                raise ValueError(f"Refusing to overwrite {name} at {step}")
            confirmed[pair] = value
            continue
        if experiment.log_metric(name, value, step=step) is None:
            raise RuntimeError("Comet did not acknowledge the metric")
        confirmed[pair] = value
        print("PUBLISHED", step, name, value, flush=True)


def worker_alive():
    with (OUT / "worker.lock").open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def main():
    key = sys.stdin.read().strip().removeprefix("COMET_API_KEY=").strip("'\"")
    # Cached empty histories can survive the subsequent successful write.
    exp = APIExperiment(api_key=key, previous_experiment=EXPERIMENT, cache=False)
    if (exp.workspace, exp.project_name, exp.id) != ("makvlad2003", "so101-pi05", EXPERIMENT):
        raise RuntimeError("Unexpected experiment")
    print("READY", exp.workspace, exp.project_name, exp.id, flush=True)
    done = set()
    confirmed = {}
    while True:
        alive = worker_alive()
        files = set(OUT.glob("timing_*.json")) | set(OUT.glob("step_*.json"))
        if files - done:
            try:
                publish(exp, sorted(files - done), confirmed)
            except ValueError:
                raise
            except Exception as error:
                print("RETRY", type(error).__name__, flush=True)
                time.sleep(60)
                continue
            done = files
        if not alive:
            return
        time.sleep(15)


if __name__ == "__main__":
    main()
