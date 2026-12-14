"""Build DPO preference pairs from the SFT model's own samples.

For each training question the SFT model writes k answers at temperature > 0. A correct one (checked by
code against the gold answer) is `chosen` and an incorrect one is `rejected`, so the pairs are on-policy and
need no judge. Questions where every sample was right or every sample was wrong give no pair.

Within a question, the shortest correct answer and the longest wrong answer are not picked on purpose:
picking by length would teach a length preference. The first correct and first wrong sample are used.
"""

from __future__ import annotations

from typing import Any

from finqa.rewards import gold_value
from finqa.scoring import PRECISE_TOL, has_answer_line, is_correct


def make_pairs(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """rows: {"id", "prompt" (messages), "gold" (text), "samples" (list of str)}.

    Returns the pairs in TRL's conversational preference format and counts of what happened.
    """
    pairs = []
    stats = {"questions": 0, "all_right": 0, "all_wrong": 0, "pairs": 0, "rejected_without_answer_line": 0}
    for row in rows:
        stats["questions"] += 1
        gold = gold_value(row["gold"])
        right = [s for s in row["samples"] if is_correct(s, gold)]
        wrong = [s for s in row["samples"] if not is_correct(s, gold)]
        if not wrong:
            stats["all_right"] += 1
            continue
        if not right:
            stats["all_wrong"] += 1
            continue
        stats["pairs"] += 1
        stats["rejected_without_answer_line"] += not has_answer_line(wrong[0])
        pairs.append(
            {
                "id": row["id"],
                "prompt": row["prompt"],
                "chosen": [{"role": "assistant", "content": right[0]}],
                "rejected": [{"role": "assistant", "content": wrong[0]}],
            }
        )
    return pairs, stats


def pass_rates(rows: list[dict[str, Any]]) -> dict[str, float]:
    """The share of samples that were right to 0.1%, per question. GRPO uses it to skip questions the SFT
    model always gets exactly right: every completion would get the same reward, so the group advantage is
    zero and the step teaches nothing. A question answered right only to 1% is kept, since the precision
    reward still separates its answers."""
    out = {}
    for row in rows:
        gold = gold_value(row["gold"])
        right = sum(is_correct(s, gold, tol=PRECISE_TOL) for s in row["samples"])
        out[row["id"]] = right / len(row["samples"])
    return out
