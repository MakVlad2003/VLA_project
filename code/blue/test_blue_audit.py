"""Regression tests for the independent blue data quality checks."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from audit_blue_camera import project
from audit_blue_motion import edge_clearance
from audit_blue_report import motion_agreement
from audit_blue_video import clip


class AuditTests(unittest.TestCase):
    def test_front_projection_uses_world_y_for_columns_and_camera_roll(self):
        appearance = {"front_roll_deg": 0, "front_span_m": .384, "front_target_m": [.2, 0, .003]}
        target = np.array([210, 20])
        xy, scale = project(appearance, target)
        np.testing.assert_allclose(xy, [423.5, 319.5])
        self.assertAlmostEqual(scale, 2)
        appearance["front_roll_deg"] = -90
        np.testing.assert_allclose(project(appearance, target)[0], [363.5, 339.5])

    def test_corner_outside_with_center_inside(self):
        target = np.eye(4)
        cube = np.repeat(target[None], 2, axis=0)
        cube[1, 0, 3] = .021
        np.testing.assert_allclose(edge_clearance(cube, target), [20, -1])

    def test_rotated_footprint_and_frame_invariance(self):
        target = np.eye(4)
        cube = target.copy()
        cube[:2, :2] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
        cube[0, 3] = .012
        expected = 40 - 12 - 20 * np.sqrt(2)
        np.testing.assert_allclose(edge_clearance(cube[None], target), [expected])
        world = np.array([[0, -1, 0, .1], [1, 0, 0, .2], [0, 0, 1, .003], [0, 0, 0, 1]])
        np.testing.assert_allclose(edge_clearance((world @ cube)[None], world), [expected])

    def test_lag_of_rerender_and_no_wrap(self):
        old = np.random.default_rng(42).random(440)
        delayed = np.r_[0, 0, old[:-2]]
        self.assertEqual(motion_agreement(delayed, old)[0], 2)
        self.assertEqual(motion_agreement(old, delayed)[0], -2)
        self.assertEqual(motion_agreement(old, old)[0], 0)
        with self.assertRaisesRegex(ValueError, "invalid motion series"):
            motion_agreement(old[1:], old)

    def test_broken_hash_rejected_before_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "wrist.mp4"
            video.write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                clip(video, "x", "wrist", 420, {0})
