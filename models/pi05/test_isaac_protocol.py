"""Replay checks for the two Isaac time limits. No simulator or GPU needed."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import isaac_protocol as protocol


def points(first, count):
    return [dict(cube=[0., 0., .04 if i < 50 else 0.], gap=.06,
                 placement_valid=first <= i < first + count) for i in range(900)]


def score(trace, success=False):
    row = dict(layout={"cube": [[0] * 4] * 3}, steps=len(trace), success=success,
               stop_reason="success" if success else "time_limit")
    return protocol.score_trial(row, trace)


class ProtocolTests(unittest.TestCase):
    def test_endpoints(self):
        trial = score(points(540, 60)[:600], True)
        self.assertEqual(trial["first_success_frame"], {
            "20s_1s": 570, "20s_2s": 600, "30s_1s": 570, "30s_2s": 600})
        trial = score(points(870, 30))
        self.assertEqual(trial["first_success_frame"], {
            "20s_1s": None, "20s_2s": None, "30s_1s": 900, "30s_2s": None})
        self.assertTrue(trial["success"])
        self.assertFalse(trial["bridge_success_2s"])

    def test_stability_and_lift(self):
        self.assertFalse(score(points(500, 29))["success"])
        for key, value in [("gap", .0499), ("placement_valid", False), ("cube", [.0031, 0, 0])]:
            trace = points(570, 40)
            trace[580][key] = value
            self.assertFalse(score(trace)["success"])
        trace = points(570, 30)
        for p in trace:
            p["cube"][2] = 0.
        self.assertFalse(score(trace)["success"])

    def test_incomplete_or_inconsistent(self):
        with self.assertRaisesRegex(ValueError, "time limit"):
            score(points(650, 50)[:600])
        with self.assertRaisesRegex(ValueError, "disagree"):
            score(points(600, 60))

    def test_restore_even_when_inference_fails(self):
        code = b"""def run():
        for i in range(600):
            stable = stable+1 if metrics['valid'] and gap>=.05 and peak>=.035 else 0
"""
        label = "pi05/sim_expert/step_026000" + protocol.SUFFIX
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "policy_rollout.py"
            path.write_bytes(code)
            inode = path.stat().st_ino
            with self.assertRaisesRegex(RuntimeError, "changed"):
                with protocol.extended_rollout(root / "runtime", label, root):
                    self.fail("Unknown bridge revisions must be left alone")
            with patch.object(protocol, "ORIGINAL", hashlib.sha256(code).hexdigest()):
                with self.assertRaises(InterruptedError):
                    with protocol.extended_rollout(root / "runtime", label, root):
                        self.assertIn(label, path.read_text())
                        self.assertIn("900 if extended else 600", path.read_text())
                        raise InterruptedError
            self.assertEqual(path.read_bytes(), code)
            self.assertEqual(path.stat().st_ino, inode)
            self.assertEqual(list(root.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
