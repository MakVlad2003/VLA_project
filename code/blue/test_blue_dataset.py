"""Run with python -m unittest discover -s code/blue -p test_blue_dataset.py."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from blue_dataset import CAMERAS, FEATURES, RENDER, check_video, digest, read_arrays


class BlueDataTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        folder = self.root / "videos/0007"
        folder.mkdir(parents=True)
        (self.root / "checks").mkdir()
        (self.root / "sim").mkdir()
        self.row = {"i": 7, "frames": 80, "source_hash": {}}
        for key in FEATURES:
            path = self.root / "sim" / f"7_{key}.npy"
            np.save(path, np.zeros((80, 6), dtype=np.float32))
            self.row["source_hash"][key] = digest(path)
        capture = {"i": 7, "frames": 80, "visual_delay_frames": 1,
                   "appearance": {"target_color": "blue"}}
        (folder / "complete.json").write_text(json.dumps(capture))
        check = {"i": 7, "frames": 80, "max_blue_pixels": {"front": 5000}, "sha256": {}}
        self.entry = {"videos": {}}
        for camera in CAMERAS:
            video = folder / f"{camera}.mp4"
            video.write_bytes(camera.encode())
            check["sha256"][camera] = digest(video)
            self.entry["videos"][camera] = [f"/runs/{RENDER}/videos/0007/{video.name}", 0]
        (self.root / "checks/7.json").write_text(json.dumps(check))

    def test_hash_and_identity(self):
        self.assertEqual(read_arrays(self.root, self.row)["action"].shape, (80, 6))
        videos = check_video(self.root, self.row, self.entry, True)
        self.assertEqual(videos["front"]["path"], "videos/0007/front.mp4")
        (self.root / videos["wrist"]["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "wrist hash"):
            check_video(self.root, self.row, self.entry, True)
        self.row["source_hash"]["action"] = "bad"
        with self.assertRaisesRegex(ValueError, "action digest"):
            read_arrays(self.root, self.row)

    def test_old_path_offset_and_wrong_camera(self):
        front = self.entry["videos"]["front"][0]
        for pair in (["/data/exports/old.mp4", 0], [front, 440], [front.replace("front", "wrist"), 0]):
            self.entry["videos"]["front"] = pair
            with self.assertRaisesRegex(ValueError, "separate blue video"):
                check_video(self.root, self.row, self.entry, True)

    def test_incomplete_or_wrong_color(self):
        meta = self.root / "videos/0007/complete.json"
        original = json.loads(meta.read_text())
        for change in ({"frames": 79}, {"appearance": {"target_color": "white"}},
                       {"i": 8}, {"visual_delay_frames": 0}):
            meta.write_text(json.dumps({**original, **change}))
            with self.assertRaises(ValueError):
                check_video(self.root, self.row, self.entry, False)
