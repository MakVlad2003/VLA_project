"""Build the release from audited blue payloads on one filesystem. Never alter the source."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np

from blue_dataset import CAMERAS, FEATURES, TASK, digest, require, training_stats
from blue_protocol import FROZEN, PARTS, PROTOCOL, verify_protocol
from finalize_blue import verify

AUDITED = "713bc08ba2fc5aea8dfa7e4eb5a28a0936e7a1c38d34a9273c3ba5fca5ac2a55"


def save(path, values):
    with path.open("x") as stream:
        json.dump(values, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


def build(source, dest):
    require(digest(source / "manifest.json") == AUDITED, "expected the audited blue source")
    raw = json.loads((source / "manifest.json").read_bytes())
    plan = json.loads(FROZEN.read_bytes())
    require(not dest.exists() and dest.name == PROTOCOL, "choose a fresh release directory")
    folder = dest.with_name(dest.name + ".partial")
    folder.mkdir()
    inputs = folder / "inputs"
    inputs.mkdir()
    for name in ("sources.json", "sim/split.json", "progress.json"):
        (inputs / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(source / "inputs" / name, inputs / name)
    require(digest(inputs / "sim/split.json") == plan["blue_split_sha256"]
            and digest(inputs / "sources.json") == plan["sources_sha256"]
            and raw["task"] == TASK, "inconsistent source")
    shutil.copyfile(FROZEN, folder / "split.json")
    manifest = {k: raw[k] for k in ("episodes", "fps", "joints", "task", "target_color", "render",
                                    "cameras", "visual_delay_frames", "scene_sha256",
                                    "sources_sha256", "blue_split_sha256")}
    manifest.update(protocol=PROTOCOL, split_sha256=digest(FROZEN), **{k: plan[k] for k in PARTS})
    verify_protocol(manifest)
    rows = manifest["episodes"]
    scenes = json.loads((inputs / "sim/split.json").read_bytes())["episodes"]
    require(len(rows) == len(scenes) == 1000, "missing episodes")
    require(len({tuple(r["cube"] + r["target"]) for r in scenes}) == len(rows), "duplicate layouts")
    for feature in FEATURES:
        require(len({r["source_hash"][feature] for r in rows}) == len(rows), "duplicate trajectory")
    require(len({r["videos"][cam]["sha256"] for r in rows for cam in CAMERAS}) == 2000, "duplicate clip")

    def link_and_verify(i):
        row = rows[i]
        require(i == row["i"] and all(row[k] == scenes[i][k] for k in ("run", "seed", "episode", "frames")),
                f"wrong source ID {i}")
        (inputs / f"videos/{i:04d}").mkdir(parents=True)
        paths = [f"sim/{i}_{k}.npy" for k in FEATURES] + [f"videos/{i:04d}/{c}.mp4" for c in CAMERAS]
        for rel in paths:
            (inputs / rel).hardlink_to(source / "inputs" / rel)
        return verify(inputs, row)

    with ThreadPoolExecutor(4) as pool:
        arrays, switches = zip(*pool.map(link_and_verify, range(len(rows))), strict=True)
    manifest["stats"] = training_stats(arrays, manifest["train"])
    save(folder / "manifest.json", manifest)
    counts, balance = {}, {}
    for part in PARTS:
        ids = manifest[part]
        counts[part] = [len(ids), sum(rows[i]["frames"] for i in ids)]
        xy = np.array([scenes[i]["cube"] + scenes[i]["target"] for i in ids])
        balance[part] = {"runs": len({rows[i]["run"] for i in ids}),
                         "cube_target_xy_mean_mm": xy.mean(axis=0).round(2).tolist(),
                         "target_y_gt_90_mm": int((xy[:, 3] > 90).sum()),
                         "target_y_lt_minus90_mm": int((xy[:, 3] < -90).sum())}
    outside = {}
    for key in FEATURES:
        values = np.concatenate([arrays[i][key] for i in manifest["val"]])
        stats = manifest["stats"][key]
        outside[key] = ((values < stats["min"]) | (values > stats["max"])).sum(axis=0).tolist()
    record = {"manifest_sha256": digest(folder / "manifest.json"), "split_sha256": digest(FROZEN),
              "counts": counts, "balance": balance, "events_close_release": switches,
              "validation_outside_training_minmax": outside, "source_manifest_sha256": AUDITED}
    save(folder / "index.json", record)
    folder.rename(dest)
    print({k: v for k, v in record.items() if k != "events_close_release"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    build(args.source, args.dest)
