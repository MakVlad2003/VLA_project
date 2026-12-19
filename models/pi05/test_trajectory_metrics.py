"""Run with python -m unittest discover -s models/pi05 -p test_trajectory_metrics.py."""

import unittest

import numpy as np

from trajectory_metrics import score, transition_scores, windows


def reference(n=443, close=174, release=316):
    ref = np.zeros((n, 6), dtype=np.float32)
    ref[:, 5] = 1.094
    ref[7:close, 5] = 39.394
    ref[release:, 5] = 39.394
    return ref


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.refs = {2: reference(), 5: reference(460, 180, 330)}

    def test_exact_and_coverage(self):
        near, other = windows(self.refs)
        counts = {i: np.zeros(len(a)) for i, a in self.refs.items()}
        partial = {i: np.full_like(a, np.nan) for i, a in self.refs.items()}
        for i, j, k in near + other:
            counts[i][j:k] += 1
        for n in counts.values():
            np.testing.assert_array_equal(n, 1)
        for i, j, k in near:
            partial[i][j:k] = self.refs[i][j:k]
        self.assertEqual(transition_scores(self.refs, partial)["close_hits"], 2)
        with self.assertRaises(ValueError):
            score(self.refs, partial)
        result = score(self.refs, self.refs)
        self.assertEqual(result["frames"], 903)
        self.assertEqual(result["joint_mae"], 0)
        self.assertEqual(result["phase_gripper_mae"], 0)
        self.assertEqual(result["release_hit_rate"], 1)

    def test_always_closed_fails(self):
        pred = {i: a.copy() for i, a in self.refs.items()}
        for a in pred.values():
            a[:, 5] = 1.094
        result = score(self.refs, pred)
        self.assertGreater(result["gripper_mae"], 20)
        self.assertEqual(result["close_hits"], 0)
        self.assertEqual(result["release_hits"], 0)
        self.assertNotIn("release_matched_mae_frames", result)

    def test_timing_and_duplicate_switches(self):
        pred = {2: reference(close=177, release=312), 5: self.refs[5].copy()}
        pred[5][185, 5] = 39.394
        result = score(self.refs, pred)
        self.assertEqual(result["close_hit_rate"], 0.5)
        self.assertEqual(result["close_unambiguous"], 1)
        self.assertEqual(result["close_matched_mae_frames"], 3)
        self.assertEqual(result["release_hit_rate"], 0.5)
        self.assertEqual(result["release_matched_mae_frames"], 2)

    def test_tail_and_invalid_reference(self):
        pred = {i: a.copy() for i, a in self.refs.items()}
        pred[2][-1, :5] += 1
        self.assertAlmostEqual(score(self.refs, pred)["joint_mae"], 1 / 903)
        with self.assertRaises(ValueError):
            windows({2: np.zeros_like(self.refs[2])})
