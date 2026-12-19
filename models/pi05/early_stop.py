"""Stop after repeated deterioration of the fixed validation score."""

import math
from dataclasses import dataclass


@dataclass
class Deterioration:
    best: float
    best_step: int
    bad_checks: int = 0
    relative_tolerance: float = 0.10
    patience: int = 3

    def observe(self, step, score):
        if not math.isfinite(score) or score < 0:
            raise ValueError(f"Invalid validation score at step {step}: {score}")
        improved = score < self.best
        if improved:
            self.best, self.best_step = score, step
        if score > self.best * (1 + self.relative_tolerance):
            self.bad_checks += 1
        else:
            self.bad_checks = 0
        return improved, self.bad_checks >= self.patience
