"""Confidence intervals and paired tests, so a difference between two models is only claimed when the
data supports it."""

from __future__ import annotations

import math
import random


def bootstrap_ci(outcomes: list[int], n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean of 0/1 outcomes."""
    if not outcomes:
        return (0.0, 0.0)
    rng = random.Random(seed)
    k = len(outcomes)
    means = sorted(sum(rng.choices(outcomes, k=k)) / k for _ in range(n))
    return (means[int(0.025 * n)], means[int(0.975 * n) - 1])


def mcnemar_exact(a: list[int], b: list[int]) -> dict[str, float]:
    """Exact two-sided McNemar test on paired 0/1 outcomes (same questions, two models).

    Only the questions where the models disagree carry information: b01 = only b right, b10 = only a right.
    """
    if len(a) != len(b):
        raise ValueError("the two models must be scored on the same questions")
    b10 = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    b01 = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = b10 + b01
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p_value": 1.0}
    k = min(b10, b01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return {"only_a": b10, "only_b": b01, "p_value": min(1.0, 2 * tail)}
