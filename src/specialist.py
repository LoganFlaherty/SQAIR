"""Calibrate predicted color confidence using development outcomes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SupportCalibration:
    upper_bounds: tuple[float, ...]
    support_rates: tuple[float, ...]
    sample_count: int

    def __post_init__(self):
        if not self.upper_bounds or len(self.upper_bounds) != len(self.support_rates):
            raise ValueError(
                "Calibration needs matching nonempty score and rate arrays."
            )
        if self.sample_count < len(self.upper_bounds):
            raise ValueError("Calibration has an inconsistent sample count.")
        if any(
            not 0 <= value <= 1 for value in (*self.upper_bounds, *self.support_rates)
        ):
            raise ValueError(
                "Calibration scores and rates must be finite probabilities."
            )
        if list(self.upper_bounds) != sorted(set(self.upper_bounds)):
            raise ValueError("Calibration score bounds must be strictly increasing.")
        if list(self.support_rates) != sorted(self.support_rates):
            raise ValueError("Calibration support rates must be nondecreasing.")

    @classmethod
    def fit(cls, scores: Sequence[float], useful: Sequence[bool]) -> SupportCalibration:
        if not scores or len(scores) != len(useful):
            raise ValueError(
                "Calibration needs paired development scores and judgments."
            )
        if any(not 0 <= score <= 1 for score in scores) or any(
            type(label) is not bool for label in useful
        ):
            raise ValueError(
                "Calibration requires finite probabilities and boolean judgments."
            )
        grouped = {}
        for score, label in zip(scores, useful, strict=True):
            count, successes = grouped.get(score, (0, 0))
            grouped[score] = (count + 1, successes + int(label))
        blocks = []
        for score, (count, successes) in sorted(grouped.items()):
            blocks.append([score, count, successes])
            while (
                len(blocks) > 1
                and blocks[-2][2] / blocks[-2][1] > blocks[-1][2] / blocks[-1][1]
            ):
                current = blocks.pop()
                previous = blocks.pop()
                blocks.append(
                    [current[0], previous[1] + current[1], previous[2] + current[2]]
                )
        return cls(
            tuple(block[0] for block in blocks),
            tuple(block[2] / block[1] for block in blocks),
            len(scores),
        )

    def predict(self, score: float) -> float:
        if not 0 <= score <= 1:
            raise ValueError(
                "The token probability must be finite and within zero and one."
            )
        index = min(
            int(np.searchsorted(self.upper_bounds, score)), len(self.upper_bounds) - 1
        )
        return self.support_rates[index]
