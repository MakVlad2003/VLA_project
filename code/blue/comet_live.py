"""Show live resource use only while the matching training job owns its run lock."""
import argparse
from collections import deque
import fcntl
import json
from pathlib import Path
import subprocess
import time

import comet_ml

from upload_metrics import PROJECT, WORKSPACE


def training(path):
    with (path / "run.lock").open("r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def resource_sample(uuid):
    cmd = ["nvidia-smi", "-i", uuid, "--query-gpu=utilization.gpu,memory.used",
           "--format=csv,noheader,nounits"]
    load, memory = subprocess.check_output(cmd, text=True, timeout=10).strip().split(",")
    return int(load), int(memory)/1024


def attach(path):
    config = comet_ml.ExperimentConfig(
        auto_output_logging=False, log_code=False, log_graph=False, parse_args=False,
        log_git_metadata=False, log_git_patch=False, auto_metric_logging=False,
        auto_param_logging=False, auto_log_co2=False, log_env_details=False,
        log_env_gpu=False, log_env_cpu=False, log_env_disk=False, log_env_host=False,
        log_env_network=False, display_summary_level=0)
    key = (path / "comet.id").read_text().strip()
    run = comet_ml.start(api_key=Path("keys/.key_comet_ml").read_text().strip(),
                         workspace=WORKSPACE, project_name=PROJECT, experiment_key=key,
                         mode="get", online=True, experiment_config=config)
    if run.get_key() != key or run.disabled:
        raise RuntimeError("Comet did not connect")
    return run


def watch(path):
    gpu = json.loads((path / "settings.json").read_bytes())["gpu"]
    tracker = attach(path)
    print("connected", path.parent.name, flush=True)
    samples = deque(maxlen=12)
    last = 0.
    try:
        while training(path):
            samples.append(resource_sample(gpu))
            if time.monotonic() - last >= 20:
                with (path / "metrics.jsonl").open("rb") as stream:
                    lines = deque(stream, maxlen=2)
                row = json.loads(lines[-1] if lines[-1].endswith(b"\n") else lines[0])
                if "step" in row:
                    values = {"gpu_util_pct": sum(s[0] for s in samples)/len(samples),
                              "gpu_memory_gib": samples[-1][1], "logged_step": row["step"]}
                    tracker.log_metrics(values, step=row["step"], epoch=row["epoch"])
                    print("live", int(time.time()), values, flush=True)
                    last = time.monotonic()
            time.sleep(2)
    finally:
        tracker.end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    target = parser.parse_args().folder.resolve(strict=True)
    with (target / "live.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if training(target):
            watch(target)
