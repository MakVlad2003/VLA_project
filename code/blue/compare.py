"""Print a matched offline comparison of three completed runs, never launching a policy."""

import argparse
import json
from pathlib import Path

from blue_dataset import digest, require
from blue_protocol import FROZEN, PROTOCOL, WINDOWS

PROFILES = ("pi05", "jepa-wm", "smolvla")


def comparison(rows, partition, manifest_sha, frames):
    require(set(rows) == set(PROFILES), "three model reports required")
    base = rows["pi05"]
    for profile, row in rows.items():
        require(row["profile"] == profile and row["partition"] == partition, "wrong policy or split")
        require(row["manifest_sha256"] == manifest_sha and row["split_sha256"] == digest(FROZEN),
                "different corpus")
        require(row["windows_per_episode"] == WINDOWS and row["metrics"]["episodes"] == 100
                and row["metrics"]["frames"] == frames,
                "incomplete evaluation or different exposure")
        keys = ("seed", "batch", "execute", "protocol")
        if not (row.get("stopped") and base.get("stopped")):
            keys += ("trained_epochs",)
        for key in keys:
            require(row[key] == base[key], f"{profile}: different {key}")
    columns = ("release_hits", "close_hits", "release_gripper_mae", "phase_joint_mae",
               "joint_mae", "gripper_mae")
    print("model", "selected_epoch", "trained_epochs", *columns, sep="\t")
    for profile in PROFILES:
        row = rows[profile]
        print(profile, row["epoch"], row["trained_epochs"], *(row["metrics"][key] for key in columns), sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=("val", "test"))
    for profile in PROFILES:
        parser.add_argument("--"+profile, required=True, dest=profile)
    args = parser.parse_args()
    root = Path("storage/runs") / PROTOCOL
    results = {p: json.loads((root / p / vars(args)[p] / (args.partition+".json")).read_bytes())
               for p in PROFILES}
    path = Path("storage/data") / PROTOCOL / "manifest.json"
    manifest = json.loads(path.read_bytes())
    frames = sum(manifest["episodes"][i]["frames"] for i in manifest[args.partition])
    comparison(results, args.partition, digest(path), frames)
