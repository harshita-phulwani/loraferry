"""Is the moved adapter as good as the old one? A paired non-inferiority test."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist


@dataclass(frozen=True)
class Verdict:
    old: float
    new: float
    worst_case: float  # one-sided lower bound on new minus old
    margin: float

    @property
    def passed(self) -> bool:
        return self.worst_case >= -self.margin


def compare(old: Sequence[bool], new: Sequence[bool], margin: float = 0.03, confidence: float = 0.95) -> Verdict:
    """Both runs answer the same examples, so only the examples where they disagree matter.

    Uses the Agresti-Min interval for paired proportions, which stays honest with few
    disagreements. "No evidence of harm" is not enough to pass: the data must rule out
    a drop larger than ``margin``.
    """
    if len(old) != len(new) or not old:
        raise ValueError("both runs need the same, non-empty examples")
    better = sum(b and not a for a, b in zip(old, new, strict=True)) + 0.5
    worse = sum(a and not b for a, b in zip(old, new, strict=True)) + 0.5
    n = len(old) + 2
    diff = (better - worse) / n
    spread = math.sqrt(max(better + worse - (better - worse) ** 2 / n, 0)) / n
    bound = diff - NormalDist().inv_cdf(confidence) * spread
    return Verdict(sum(old) / len(old), sum(new) / len(new), bound, margin)
