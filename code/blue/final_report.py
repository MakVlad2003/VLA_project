"""Plot errors of the selected checkpoint from saved predictions. Never invoke a model."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import time

import numpy as np

from blue_dataset import digest, read_arrays, require
from blue_protocol import PROTOCOL, verify_protocol
from compare import PROFILES, comparison
from pi05.trajectory_metrics import events


def curves(pairs):
    by_progress, closing, opening = [], [], []
    for ref, pred in pairs:
        require(ref.shape == pred.shape and np.isfinite(pred).all(), "invalid prediction")
        close, release = events(ref)
        errors = np.abs(pred.astype(np.float64) - ref)
        by_progress.append([np.mean(block, axis=0) for block in np.array_split(errors, 100)])
        closing.append(errors[close-15:close+16, 5])
        opening.append(errors[release-15:release+16, 5])
    average = np.mean(by_progress, axis=0)
    progress = np.arange(100) + .5
    times = np.arange(-15, 16)
    return {
        "joint_mae_by_percent": (progress, average[:, :5].mean(axis=1)),
        "gripper_mae_by_percent": (progress, average[:, 5]),
        "gripper_mae_frames_from_close": (times, np.mean(closing, axis=0)),
        "gripper_mae_frames_from_release": (times, np.mean(opening, axis=0)),
    }


def publish(folder, manifest, data):
    from comet_ml import APIExperiment
    from upload_metrics import PROJECT, WORKSPACE

    exp = APIExperiment(api_key=Path("keys/.key_comet_ml").read_text().strip(),
                        previous_experiment=(folder / "comet.id").read_text().strip())
    require(exp.workspace == WORKSPACE and exp.project_name == PROJECT, "wrong project")
    for split in ("val", "test"):
        row = json.loads((folder / f"{split}.json").read_bytes())
        require(row["manifest_sha256"] == digest(data / "manifest.json") and row["partition"] == split
                and row["profile"] == folder.parent.name, "wrong report")
        with np.load(folder / f"{split}.npz", allow_pickle=False) as archive:
            require(set(archive.files) == set(map(str, manifest[split])), "wrong prediction IDs")
            pairs = ((read_arrays(data / "inputs", manifest["episodes"][i])["action"],
                      archive[str(i)]) for i in manifest[split])
            lines = curves(pairs)
        for key, (x, y) in lines.items():
            result = exp.log_curve(split + "_" + key, x=x.tolist(), y=y.tolist(), overwrite=True)
            require(result is not None, "upload not acknowledged")
    (folder / "curves.done").touch()
    print("published", folder.parent.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    args = parser.parse_args()
    data = Path("storage/data") / PROTOCOL
    manifest = json.loads((data / "manifest.json").read_bytes())
    verify_protocol(manifest)
    root = Path("storage/runs") / PROTOCOL
    folders = {p: root / p / args.run for p in PROFILES}
    while True:
        for folder in folders.values():
            if (folder / "test.json").exists() and not (folder / "curves.done").exists():
                try:
                    publish(folder, manifest, data)
                except Exception as exc:
                    print("curve upload failed", folder.parent.name, type(exc).__name__, flush=True)
        if all((d / "test.json").exists() for d in folders.values()):
            for split in ("val", "test"):
                rows = {p: json.loads((d / f"{split}.json").read_bytes()) for p, d in folders.items()}
                frames = sum(manifest["episodes"][i]["frames"] for i in manifest[split])
                with redirect_stdout(io.StringIO()) as table:
                    comparison(rows, split, digest(data / "manifest.json"), frames)
                (root / f"{args.run}-{split}.tsv").write_text(table.getvalue())
            if all((d / "curves.done").exists() for d in folders.values()):
                return
        time.sleep(60)


if __name__ == "__main__":
    main()
