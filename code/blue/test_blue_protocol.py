"""Lightweight tests for partition isolation, observation-only inference and evaluation."""

from contextlib import redirect_stdout
import io
import json
import unittest

import torch

from blue_protocol import FROZEN, PARTS, SIZES, validate_groups
from blue_dataset import TASK, digest
from experiment import predict
from fit import rank
from compare import comparison, PROFILES


class ProtocolTest(unittest.TestCase):
    def test_locked_ids(self):
        plan = json.loads(FROZEN.read_bytes())
        self.assertEqual(tuple(len(plan[k]) for k in PARTS), SIZES)
        self.assertEqual(sorted(i for k in PARTS for i in plan[k]), list(range(1000)))
        self.assertTrue({152, 163, 411, 943} <= {i for k in PARTS for i in plan[k]})

    def test_source_leakage_and_overlap(self):
        plan = json.loads(FROZEN.read_bytes())
        rows = [dict(seed=i, run=str(i)) for i in range(1000)]
        validate_groups(plan, rows)
        for key in ("seed", "run"):
            a, b = plan["val"][0], plan["test"][0]
            rows[b][key] = rows[a][key]
            with self.assertRaisesRegex(ValueError, "leakage"):
                validate_groups(plan, rows)
            rows[b] = dict(seed=b, run=str(b))
        plan["train"][0] = plan["val"][0]
        with self.assertRaisesRegex(ValueError, "coverage"):
            validate_groups(plan, rows)

    def test_inference_never_sees_labels_or_future_video(self):
        class Spy:
            config = type("Config", (), {"chunk_size": 7})

            def eval(self):
                pass

            def reset(self):
                pass

            def predict_action_chunk(self, inputs):
                self.seen = inputs
                return torch.zeros(1, 7, 6)

        policy = Spy()
        x = torch.zeros(1, 8, 3, 5, 6)
        x[:, 1:] = 1
        raw = {"task": [TASK], "observation.state": torch.zeros(1, 6),
               "observation.images.front": x, "observation.images.wrist": x,
               "episode_index": [2], "action": torch.ones(1, 7, 6)}
        predict((policy, dict, lambda a: a), raw, "cpu")
        self.assertEqual(set(policy.seen), set(raw)-{"action", "episode_index"})
        self.assertEqual(policy.seen["observation.images.front"].sum(), 0)

    def test_validation_selection(self):
        metrics = {"release_hits": 40, "close_hits": 80, "release_gripper_mae": 3, "phase_joint_mae": 2}
        self.assertGreater(rank(dict(metrics, release_hits=41, close_hits=79)), rank(metrics))

    def test_comparison_rejects_split_change(self):
        rows = {p: {"partition": "val", "profile": p} for p in PROFILES}
        with self.assertRaisesRegex(ValueError, "wrong policy or split"):
            comparison(rows, "test", "abc", 100)

    def test_comparison_requires_matching_budget_and_complete_predictions(self):
        metrics = dict(episodes=100, frames=44470, release_hits=40, close_hits=80,
                       release_gripper_mae=3, phase_joint_mae=2, joint_mae=1, gripper_mae=2)
        rows = {p: dict(partition="val", profile=p, epoch=1, trained_epochs=2, seed=61400, protocol="blue",
                        windows_per_episode=32, execute=7, batch=64, metrics=metrics.copy(),
                        manifest_sha256="abc", split_sha256=digest(FROZEN)) for p in PROFILES}
        with redirect_stdout(io.StringIO()) as table:
            comparison(rows, "val", "abc", 44470)
        self.assertEqual(len(table.getvalue().splitlines()), 4)
        rows["smolvla"]["trained_epochs"] += 1
        with self.assertRaisesRegex(ValueError, "different trained_epochs"):
            comparison(rows, "val", "abc", 44470)
        rows["smolvla"]["trained_epochs"] -= 1
        rows["jepa-wm"]["metrics"]["frames"] -= 1
        with self.assertRaisesRegex(ValueError, "incomplete"):
            comparison(rows, "val", "abc", 44470)


if __name__ == "__main__":
    unittest.main()
