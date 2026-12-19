"""Exercise multi-episode indexing without reading any experiment data."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from blue_training import BlueWindows, CAMERAS, JEPA_CAMERAS, JOINTS, PI_CAMERAS
from blue_training import RENDER, SPLIT_SHA, TASK, digest
from fit import evaluate


class WindowTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        split = self.root / "inputs/sim/split.json"
        split.parent.mkdir(parents=True)
        split.write_text("{}")
        source = self.root / "inputs/sources.json"
        source.write_text("{}")
        manifest = {"task": TASK, "target_color": "blue", "render": RENDER,
                    "split_sha256": SPLIT_SHA, "blue_split_sha256": digest(split),
                    "sources_sha256": digest(source), "fps": 30, "visual_delay_frames": 1,
                    "joints": JOINTS, "cameras": list(CAMERAS), "train": [0, 2], "val": [1],
                    "stats": {}, "episodes": [{"i": i, "run": str(i), "frames": 420+i} for i in range(3)]}
        handle = self.root / "manifest.json"
        handle.write_text(json.dumps(manifest))
        self.index = self.root / "index.json"
        self.index.write_text(json.dumps({"manifest_sha256": digest(handle),
                                          "events_close_release": [[150, 300]] * 3}))

    @staticmethod
    def load(_, row, profile):
        n = row["frames"]
        steps = np.arange(n, dtype=np.float32)[:, None] + np.zeros((n, 6), dtype=np.float32)
        keys = PI_CAMERAS if profile in ("pi05", "smolvla") else JEPA_CAMERAS
        return {"action": steps, "observation.state": steps.copy(),
                **{k: torch.arange(n).view(n, 1, 1, 1) for k in keys}}

    @patch("blue_training.episode_data", side_effect=load)
    def test_bounds_and_time(self, _):
        for profile, span in (("smolvla", 50), ("pi05", 50), ("jepa", 7), ("jepa-wm", 8)):
            ds = BlueWindows(self.root, profile)
            self.assertEqual(len(ds), 842 - 2*(span-1))
            self.assertEqual(ds.locate(420-span), (0, 420-span))
            self.assertEqual(ds.locate(421-span), (2, 0))
            for invalid in [(1, 0), (0, -1), (0, 421-span), -1, len(ds)]:
                with self.assertRaises(IndexError):
                    ds[invalid]
            item = ds[2, 14]
            self.assertEqual(item["observation.state"][0], 14)
            self.assertEqual(item["action"][-1, 0], 14 + ds.horizon - 1)
            if profile == "jepa-wm":
                self.assertEqual(item[JEPA_CAMERAS[0]][-1, 0, 0, 0], 21)

    @patch("blue_training.episode_data", side_effect=load)
    def test_eval_is_causal_through_final_frame(self, _):
        for profile in ("pi05", "jepa", "jepa-wm", "smolvla"):
            ds = BlueWindows(self.root, profile, "val", observations_only=True)
            self.assertEqual(len(ds), 421)
            row = ds[420]
            self.assertNotIn("action", row)
            self.assertEqual(row["observation.state"][0], 420)
            for key, value in row.items():
                if key.startswith("observation.images"):
                    self.assertEqual(value.ndim, 3)

    @patch("blue_training.episode_data", side_effect=load)
    def test_full_validation_scores_the_last_short_block(self, _):
        # Frame 420 is alone in the final query. Both 7- and 50-step policies must score it.
        ref = np.zeros((421, 6), dtype=np.float32)
        ref[:, 0] = np.arange(len(ref))
        ref[10:150, 5] = ref[300:, 5] = 39

        def response(horizon, raw, device):
            self.assertNotIn("action", raw)
            starts = raw["frame_index"].numpy()
            offsets = starts[:, None] + np.arange(horizon)
            return torch.from_numpy(ref[offsets.clip(max=len(ref)-1)])

        with patch("fit.read_arrays", return_value={"action": ref}), patch("fit.predict", response):
            for profile, horizon in (("pi05", 50), ("smolvla", 50), ("jepa-wm", 7)):
                scores, predictions = evaluate(horizon, self.root, profile, "val", "cpu")
                np.testing.assert_array_equal(predictions[1], ref)
                self.assertEqual(scores["frames"], 421)
                self.assertEqual(scores["release_hits"], 1)
                self.assertEqual(scores["close_hits"], 1)
                self.assertEqual(scores["joint_mae"], 0)

    def test_budget_and_split(self):
        for profile in ("pi05", "jepa", "jepa-wm"):
            ds = BlueWindows(self.root, profile)
            self.assertEqual(ds.coverage(), ds.coverage())
            self.assertNotEqual(ds.coverage(), ds.coverage(epoch=1))
            anchors = ds.coverage(anchor_events=True)
            self.assertEqual(len(set(anchors)), 64)
            for i in (0, 2):
                self.assertIn((i, 147), anchors)
                self.assertIn((i, 297), anchors)
            with self.assertRaises(ValueError):
                BlueWindows(self.root, profile, "val").coverage()

    def test_mutated_manifest(self):
        with (self.root / "manifest.json").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "manifest"):
            BlueWindows(self.root, "pi05")
