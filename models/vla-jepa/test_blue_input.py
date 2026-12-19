"""CPU contract tests for the blue data adapter, independent of weights and SSH."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from blue_input import IMAGES, blue, window
from download import verify


class InputTest(unittest.TestCase):
    def setUp(self):
        self.row = {"i": 12, "frames": 12}
        self.arrays = {
            "action": np.arange(72, dtype="float32").reshape(12, 6),
            "observation.state": np.arange(72, dtype="float32").reshape(12, 6) + 10,
        }

    @staticmethod
    def clip(root, row, camera, start, count):
        ticks = torch.arange(start, start + count) + (100 if camera == "wrist" else 0)
        return ticks[:, None, None, None].expand(-1, 3, 5, 6)

    @patch("blue_input.read_clip", side_effect=clip)
    def test_video_context_and_current_state(self, _):
        sample = window(None, self.row, self.arrays, 4, True)
        self.assertEqual(sample["task"], [blue.TASK])
        self.assertEqual(sample[IMAGES[0]].shape, (1, 8, 3, 5, 6))
        self.assertEqual(sample[IMAGES[0]][0, 0, 0, 0, 0], 4)
        self.assertEqual(sample[IMAGES[1]][0, -1, 0, 0, 0], 111)
        self.assertEqual(sample["observation.state"].shape, (1, 6))
        np.testing.assert_array_equal(sample["observation.state"][0], self.arrays["observation.state"][4])
        np.testing.assert_array_equal(sample["action"][0], self.arrays["action"][4:11])

    @patch("blue_input.read_clip", side_effect=clip)
    def test_edges_and_single_frame(self, _):
        for wm, end in [(False, 5), (True, 4)]:
            for start in [-1, end + 1]:
                with self.assertRaisesRegex(ValueError, "outside"):
                    window(None, self.row, self.arrays, start, wm)
        sample = window(None, self.row, self.arrays, 5, False)
        self.assertEqual(sample[IMAGES[1]].shape, (1, 3, 5, 6))
        self.assertEqual(sample["action"][0, -1, -1], 71)

    def test_reject_modified_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            path.write_bytes(b"abc")
            entry = {"size": 3, "blobId": "f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f"}
            self.assertEqual(verify(path, entry), entry["blobId"])
            path.write_bytes(b"abd")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                verify(path, entry)
