"""Cross-check the overhead blue square position against the recorded camera and layout."""

import argparse
import csv
import json
from pathlib import Path

import av
import cv2
import numpy as np

from audit_blue_video import blue_mask
from blue_dataset import digest, require


def project(appearance, target_mm):
    # Approximate projection near the tabletop. Image x follows world y, y follows world x.
    scale = 768 / (1000 * appearance["front_span_m"])
    center = 1000 * np.array(appearance["front_target_m"][:2])
    x, y = (target_mm - center)[::-1]
    angle = -np.deg2rad(appearance["front_roll_deg"])
    c, s = np.cos(angle), np.sin(angle)
    return [383.5, 299.5] + scale * np.array([c*x - s*y, s*x + c*y]), scale


def fit_square(video, scale):
    # A hand can hide one side of the target throughout a single keyframe.
    votes = np.zeros((150, 192), dtype=int)
    with av.open(str(video)) as clip:
        for i, frame in enumerate(clip.decode(video=0)):
            if i % 6 == 0:
                votes += blue_mask(frame)
    y, x = np.where(votes >= 2)
    require(x.size > 0, f"{video}: no persistent blue region")
    center, sides, _ = cv2.minAreaRect(np.column_stack((x, y)).astype("float32") * 4)
    require(np.max(np.abs(np.array(sides)/scale - 80)) < 6, f"{video}: review target size")
    return center


def check(folder, report):
    inputs = folder / "inputs"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    require(digest(inputs / "sim/split.json") == manifest["blue_split_sha256"]
            and digest(inputs / "sources.json") == manifest["sources_sha256"], "source changed")
    scenes = json.loads((inputs / "sim/split.json").read_bytes())["episodes"]
    sources = json.loads((inputs / "sources.json").read_bytes())["episodes"]
    results = []
    with (report / "video.jsonl").open() as stream:
        for i, (scene, row, line) in enumerate(zip(scenes, sources, stream, strict=True)):
            clip = json.loads(line)
            entry = manifest["episodes"][i]["videos"]["front"]
            require(clip["i"] == row["i"] == i and clip["front"]["sha256"] == entry["sha256"],
                    f"{i}: video provenance")
            expected, scale = project(row["appearance"], scene["target"])
            area, x, y = max(clip["front"]["blue"].values(), key=lambda key: key[0])
            require(area > 0, f"{i}: blue target not detected")
            error = np.linalg.norm([x, y] - expected)
            fraction = area / (80*scale)**2
            refit = bool(error > 3 or fraction < .95)
            measured = fit_square(inputs / entry["path"], scale) if refit else [x, y]
            final = np.linalg.norm(measured - expected)
            require(final <= 3, f"{i}: review front camera, error {final:.2f} px")
            results.append(dict(i=i, x_px=expected[0], y_px=expected[1], area_ratio=fraction,
                                initial_px=error, refit=refit, residual_px=final))
    require(len(results) == 1000, "missing episode")
    with (report / "front.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    print("Refit", [r["i"] for r in results if r["refit"]])
    print("Residual px p50/p95/max", np.percentile([r["residual_px"] for r in results], [50, 95, 100]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    check(args.folder, args.report)
