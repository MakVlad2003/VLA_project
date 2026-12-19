"""Keep the best verified command MAE and the latest verified checkpoint."""

import argparse
import json
import math
import re
import shutil
from pathlib import Path


STORAGE = Path("/home/makarov_vd/VLA_storage")
ROOT = STORAGE / "checkpoints/pi05"
MAE = "val/joint_mae_midpoints"
COVERAGE = "expert/sim-only/so101-sim-expert-coverage-20261217"
REPLAY = STORAGE / "runs/pi05_coverage_eval_20261217/coverage2000_summary.json"
GROUPS = {
    "real-lora": ("real-only/so101-real-lora-gpu1-20261216",),
    "sim-lora": ("sim-only/so101-sim-lora-gpu1-20261216",),
    "real-expert": ("expert/real-only/so101-real-expert-gpu1-5000-20261216",),
    "sim-expert": ("expert/sim-only/so101-sim-expert-gpu2-5000-20261216",),
    "coverage": (COVERAGE, COVERAGE + "-continuation"),
}


def load_checkpoints(root, directories):
    checkpoints = []
    for relative in directories:
        run = root / relative
        if not run.exists():
            continue
        if run.resolve() != run or not run.is_dir():
            raise ValueError(f"Expected a regular directory: {run}")
        for path in sorted(run.glob("step_*")):
            match = re.fullmatch(r"step_(\d{6,})", path.name)
            if not match or path.resolve() != path or not path.is_dir():
                raise ValueError(f"Unexpected checkpoint path: {path}")
            files = list(path.iterdir())
            if any(file.is_symlink() or not file.is_file() for file in files):
                raise ValueError(f"Unexpected checkpoint member: {path}")
            step = int(match[1])
            proof = json.loads((path / "verified.json").read_text())
            score = json.loads((path / "run.json").read_text())["val"][MAE]
            weights = path / ("expert.safetensors" if relative.startswith("expert/") else "adapter_model.safetensors")
            if proof.get("reloaded") is not True or proof.get("step") != step:
                raise ValueError(f"Checkpoint lacks matching verification: {path}")
            if not math.isfinite(score) or score < 0 or weights.stat().st_size == 0:
                raise ValueError(f"Invalid score or empty weights: {path}")
            checkpoints.append((step, score, path))
    return checkpoints


def retain(root, groups, protect_coverage_2000, apply=False):
    plan = {}
    candidates = []
    for group in groups:
        rows = load_checkpoints(root, GROUPS[group])
        if not rows:
            continue
        latest = max(rows, key=lambda row: row[0])[2]
        best = min(rows, key=lambda row: (row[1], -row[0]))[2]
        retain_paths = {best, latest}
        pinned = root / COVERAGE / "step_002000"
        if group == "coverage" and protect_coverage_2000 and any(row[2] == pinned for row in rows):
            retain_paths.add(pinned)
        remove = [path for _, _, path in rows if path not in retain_paths]
        candidates.extend(remove)
        plan[group] = {
            "best": str(best.relative_to(root)),
            "latest": str(latest.relative_to(root)),
            "pinned": sorted(str(path.relative_to(root)) for path in retain_paths - {best, latest}),
            "remove": [str(path.relative_to(root)) for path in remove],
        }
    total = sum(file.stat().st_size for path in candidates for file in path.iterdir())
    if apply:
        for path in candidates:
            # Keep compact audit and evaluation metadata outside the checkpoint namespace.
            archived = path.parent / "retired_metadata" / path.name
            archived.mkdir(parents=True, exist_ok=True)
            for name in ("run.json", "verified.json", "train_stats.json", "split.json"):
                file = path / name
                if file.exists():
                    shutil.copyfile(file, archived / name)
            shutil.rmtree(path)
    return {"applied": apply, "pruned_bytes": total, "groups": plan}


def coverage_finished():
    if not REPLAY.is_file():
        return False
    result = json.loads(REPLAY.read_text())
    return result.get("trials") == 5 and str(result.get("checkpoint", "")).endswith("/step_002000")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=tuple(GROUPS), action="append")
    parser.add_argument("--apply", action="store_true", help="Remove obsolete checkpoints after verifying the retained files")
    args = parser.parse_args()
    print(json.dumps(retain(ROOT, args.group or GROUPS, not coverage_finished(), args.apply), indent=2))
