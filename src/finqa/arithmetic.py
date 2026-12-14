"""Check the arithmetic in a model's working, to catch a right answer reached by wrong steps.

The reward only looks at the final answer, so RL could learn to land on it without the working being right.
This re-does every line of the form `a <op> b = c` and reports the lines where c is wrong. Lines it can't
read (prose, table steps) are skipped, not counted as wrong.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_NUM = r"-?\d[\d,]*(?:\.\d+)?%?"
_LINE = re.compile(rf"({_NUM})\s*([-+*/x×÷^])\s*({_NUM})\s*=\s*({_NUM})")
REL_TOL = 0.01


def _num(text: str) -> float:
    value = float(text.replace(",", "").rstrip("%"))
    return value / 100 if text.endswith("%") else value


def _apply(a: float, op: str, b: float) -> float | None:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op in ("*", "x", "×"):
        return a * b
    if op in ("/", "÷"):
        return a / b if b else None
    if op == "^":
        try:
            return a**b
        except OverflowError:
            return None
    return None


@dataclass(frozen=True)
class Check:
    checked: int
    wrong: int

    @property
    def consistent(self) -> bool:
        return self.wrong == 0


def check(text: str) -> Check:
    checked = wrong = 0
    for a, op, b, c in _LINE.findall(text):
        try:
            expected = _apply(_num(a), op, _num(b))
            stated = _num(c)
        except ValueError:
            continue
        if expected is None:
            continue
        checked += 1
        if abs(expected - stated) > REL_TOL * max(abs(expected), 1e-9):
            wrong += 1
    return Check(checked, wrong)
