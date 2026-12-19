"""Run with python -m unittest discover -s code -p test_so101_sysid.py."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from so101_sysid import degrees, load_episodes, response, tracking


class SysidTest(unittest.TestCase):
    def test_signed_lag_no_wrap(self):
        x = np.random.default_rng(42).normal(size=90).cumsum()
        y = np.r_[np.zeros(3), x[:-3]]
        for a, b, frames in ((x, y, 3), (y, x, -3)):
            result = tracking([(a, b)])
            self.assertEqual(result["lag_frames"], frames)
            self.assertAlmostEqual(result["lag_ms"], frames * 1000 / 30)
            self.assertEqual(result["aligned"]["rmse_deg"], 0.)
        flat = tracking([(x * 0, y)])
        self.assertIsNone(flat["lag_frames"])
        self.assertNotIn("aligned", flat)

    def test_different_gripper_encodings(self):
        x = np.ones((30, 6))
        x[:, 5] = 1.0942760705947876
        self.assertAlmostEqual(degrees(x, "action")[0, 5], 0.)
        x[:, 5] = 20.564516067504883
        self.assertAlmostEqual(degrees(x, "state")[0, 5], 21.91527923)
        x[:, 5] = 0
        with self.assertRaisesRegex(ValueError, "clipped"):
            degrees(x, "state")

    def test_directional_overshoot(self):
        for direction in (1, -1):
            u = np.r_[np.zeros(12), np.full(40, 8.)] * direction
            y = u.copy()
            y[14] += 2 * direction
            report = response([(u, y)])
            self.assertEqual(report["brakes"], 1)
            self.assertEqual(report["overshoot_deg"], [2., 2.])

    def test_no_pair_by_length_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "paired"
            real.mkdir()
            (root / "manifest.csv").write_text("file,frames,sim_index\ne.npz,60,8\n")
            a = np.ones((60, 6))
            np.savez(root / "e.npz", action=a, state=a)
            values = dict(time_s=np.arange(60) / 30, sent_deg=degrees(a, "action"), state_deg=a)
            np.savez(real / "e.npz", sim_index=8, **values)
            self.assertEqual(len(load_episodes(root, real)), 1)
            for wrong in ({"sim_index": 9}, {"sent_deg": a * 2}, {"time_s": np.arange(60) / 20}):
                np.savez(real / "e.npz", **{"sim_index": 8, **values, **wrong})
                with self.assertRaises(ValueError):
                    load_episodes(root, real)
