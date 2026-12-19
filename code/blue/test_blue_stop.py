"""NO GPU or dataset required for stopping and sample-order regression tests."""
import unittest
from types import SimpleNamespace
import torch

from blue_pipeline import packs
from blue_stop import stop_evidence
from experiment import BATCH
from fit import restore


def point(epoch, train, val, hits):
    return {"epoch": epoch, "train_probe_loss": train, "val_loss": val,
            "validation": {"release_hits": hits, "close_hits": 90, "release_gripper_mae": 2,
                           "phase_joint_mae": 1}}


class ProtocolTests(unittest.TestCase):
    def test_only_sustained_generalization_gap_stops_training(self):
        rows = [point(1, .2, .2, 85), point(2, .17, .22, 83), point(3, .15, .214, 81)]
        self.assertFalse(stop_evidence(rows)["stop"])
        self.assertTrue(stop_evidence(rows + [point(4, .14, .21, 83)])["stop"])
        self.assertFalse(stop_evidence(rows + [point(4, .14, .19, 90)])["stop"])
        self.assertFalse(stop_evidence([point(1, .15, .2, 70)] +
                                       [point(e, .2, .24, 60) for e in range(2, 10)])["stop"])
        self.assertFalse(stop_evidence([point(e, .1, .11, 80) for e in range(1, 10)])["stop"])

    def test_equal_composition_of_updates(self):
        order = [(i, s) for i in range(800) for s in range(32)]
        data = SimpleNamespace(coverage=lambda e, s: order, ids=range(800))
        blocks = packs(data, 0)
        self.assertEqual(blocks, packs(data, 0))
        self.assertNotEqual(blocks, packs(data, 1))
        self.assertEqual(sorted(row for pack in blocks for row in pack), order)
        first = [x for batch in zip(*blocks[:32], strict=True) for x in batch][:BATCH]
        self.assertEqual(len(set(i for i, t in first)), 32)

    def test_resume_rejects_mismatched_trainable_weights(self):
        params = {"weight": torch.zeros((2, 3))}
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            restore(params, {"weights": {"weight": torch.zeros((3, 2))}})
