"""Verify the December handoff on CPU. Optionally read mounted sim exports."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "models/pi05/coverage"
RUNTIME = ROOT / "storage/runtime/pi05-train"
RUN = "so101-sim-expert-coverage-20261217-continuation"
LAUNCH = RUNTIME / "launches" / RUN
RESUME = RUNTIME / "logs" / RUN / "resume"


def verify_state():
    import torch

    split = LAUNCH / "sim_split.json"
    saved = torch.load(
        RESUME / "step_027000/state.pt", map_location="cpu", weights_only=True, mmap=True
    )
    split_hash = hashlib.sha256(split.read_bytes()).hexdigest()
    if saved["step"] != 27000 or saved["split_sha256"] != split_hash:
        raise ValueError("Unexpected step or split")
    stop = saved["stopping"]
    if saved["stopped"] or stop["best_step"] != 26000 or stop["bad_checks"] >= stop["patience"]:
        raise ValueError("Unexpected early stopping state")
    for key in ("cpu_rng", "cuda_rng"):
        if saved[key].dtype != torch.uint8 or not saved[key].numel():
            raise ValueError(f"Invalid {key}")
    optimizer = saved["optimizer"]
    params = [p for group in optimizer["param_groups"] for p in group["params"]]
    if not params or not optimizer["state"] or not set(optimizer["state"]).issubset(params):
        raise ValueError("Invalid optimizer parameter groups")
    for state in optimizer["state"].values():
        if not {"step", "exp_avg", "exp_avg_sq"} <= state.keys():
            raise ValueError("Missing AdamW moments or step")
    print("CPU checked step 27000, AdamW fields, RNG, early stopping and split")


def check_exports(exports):
    # Use the runner's CPU branch with read-only files instead of its Docker-only socket.
    import runner

    def fetch(relative, limit):
        path = (exports / relative).resolve(strict=True)
        if not path.is_relative_to(exports) or not path.is_file():
            raise ValueError(f"Invalid export path: {relative}")
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"Export exceeds the runner limit: {relative}")
        return data

    runner.SPLIT = LAUNCH / "sim_split.json"
    runner.fetch = fetch
    runner.load_views = runner.make_video_loader(fetch)
    runner.run(argparse.Namespace(mode="check"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exports", type=Path, help="Local read-only mount of mark-pc's data/exports"
    )
    args = parser.parse_args()
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", VLA_WORKSPACE=str(ROOT), PI05_TOKENIZER_SOURCE="google-openpi"
    )
    subprocess.run(
        ["sha256sum", "--check", "--strict", "--quiet", PACKAGE / "transfer.sha256"],
        cwd=ROOT,
        check=True,
    )
    if (LAUNCH / "runner.py").read_bytes() != (PACKAGE / "runner.py").read_bytes():
        raise ValueError("Launch runner differs from the saved runner")
    verify_state()
    if args.exports:
        check_exports(args.exports.resolve(strict=True))


if __name__ == "__main__":
    main()
