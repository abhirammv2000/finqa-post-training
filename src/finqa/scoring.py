"""Read the model's final answer and decide whether it is right.

The model is asked to end with `Answer: <number>` (or `Answer: yes` / `Answer: no`). The last such line
counts. If there is none, the answer is wrong: following the format is part of the task, and the RL reward
depends on it.

FinQA's gold answers mix scales. A percentage change is usually stored as a ratio (0.0164) but sometimes
already multiplied by 100 (1.64), and a model asked for a percentage often writes "1.64%". So two scores
are reported:

- strict: the number as written (a trailing % divides it by 100) must match the gold value.
- scale-tolerant (the headline): the number also counts if it matches at 100x or 1/100x, which forgives
  only the percent ambiguity, never a different number.

"Match" means within 1% of the gold value, which allows rounding to about 3 significant digits and not
more. A gold value of 0 must be hit exactly (to 1e-9).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

REL_TOL = 0.01

_ANSWER = re.compile(r"answer\s*[:=]\s*(.+)", re.IGNORECASE)
_NUMBER = re.compile(r"-?\(?\$?\s*-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


@dataclass(frozen=True)
class Parsed:
    """The final answer: a number, 'yes'/'no', or None when the model gave no usable answer line."""

    value: float | str | None
    percent: bool = False


def parse_answer(text: str) -> Parsed:
    lines = [m.group(1).strip() for m in _ANSWER.finditer(text)]
    if not lines:
        return Parsed(None)
    raw = lines[-1].strip().strip("*").strip().replace("−", "-")  # a typographic minus is still a minus
    low = raw.lower().rstrip(".")
    if low.startswith("yes"):
        return Parsed("yes")
    if low.startswith("no") and not re.match(r"no\s*\d", low):
        return Parsed("no")
    m = _NUMBER.search(raw)
    if not m:
        return Parsed(None)
    token = m.group(0)
    negative = token.strip().startswith("-") or token.strip().startswith("(")
    digits = re.sub(r"[^\d.]", "", token)
    try:
        value = float(digits)
    except ValueError:
        return Parsed(None)
    after = raw[m.end():].lstrip()
    return Parsed(-value if negative else value, percent=after.startswith("%"))


def close(a: float, b: float) -> bool:
    if b == 0:
        return abs(a) <= 1e-9
    return math.isfinite(a) and abs(a - b) <= REL_TOL * abs(b)


def is_correct(text: str, gold: float | str, scale_tolerant: bool = True) -> bool:
    p = parse_answer(text)
    if p.value is None:
        return False
    if isinstance(gold, str) or isinstance(p.value, str):
        return isinstance(gold, str) and isinstance(p.value, str) and p.value == gold.strip().lower()
    value = p.value / 100.0 if p.percent else p.value
    if close(value, gold):
        return True
    if not scale_tolerant:
        return False
    return close(p.value, gold) or close(p.value * 100.0, gold) or close(p.value / 100.0, gold)


def has_answer_line(text: str) -> bool:
    return parse_answer(text).value is not None
