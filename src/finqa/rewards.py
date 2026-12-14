"""The GRPO rewards. Both are checked by code, so there is no reward model to fool or pay for.

- correctness: 1 if the final answer matches the gold answer (finqa.scoring, strict scale), else 0.
- precision: 1 if it also matches to 0.1%. The SFT model gets the numbers and operations right but does the
  division roughly: 247 of its 597 right dev answers were off by 0.1% to 1% (median 0.33%). This reward is
  the only one that separates those from exact answers, so RL has something to improve on them.
- format: 1 if the completion ends with exactly one answer line, else 0. Weighted low (see configs/grpo.yaml):
  it only stops the model drifting away from the format the correctness check needs.

TRL calls each function with the completions and every other dataset column as a keyword argument, so the
dataset carries `gold` as text ("0.01639", "yes").
"""

from __future__ import annotations

from typing import Any

from finqa.scoring import _ANSWER, PRECISE_TOL, is_correct


def gold_value(text: str) -> float | str:
    t = str(text).strip().lower()
    return t if t in ("yes", "no") else float(t)


def completion_text(completion: Any) -> str:
    """A completion is a string, or a list of chat messages whose last one is the model's."""
    if isinstance(completion, str):
        return completion
    return completion[-1]["content"] if completion else ""


def correctness(completions: list[Any], gold: list[str], **_: Any) -> list[float]:
    pairs = zip(completions, gold, strict=True)
    return [1.0 if is_correct(completion_text(c), gold_value(g)) else 0.0 for c, g in pairs]


def precision(completions: list[Any], gold: list[str], **_: Any) -> list[float]:
    pairs = zip(completions, gold, strict=True)
    return [1.0 if is_correct(completion_text(c), gold_value(g), tol=PRECISE_TOL) else 0.0 for c, g in pairs]


def ends_with_one_answer_line(text: str) -> bool:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return bool(lines) and len(_ANSWER.findall(text)) == 1 and _ANSWER.search(lines[-1]) is not None


def answer_format(completions: list[Any], **_: Any) -> list[float]:
    return [1.0 if ends_with_one_answer_line(completion_text(c)) else 0.0 for c in completions]
