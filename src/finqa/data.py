"""Load FinQA, check each gold program, and build the prompts every stage shares.

The raw files are the FinQA authors' train/dev/test JSON (github.com/czyssrs/FinQA, MIT). An example is
kept only if running its gold program reproduces its stored answer (`exe_ans`); the rest have a wrong or
unrunnable program, so their worked steps can't be trusted as training targets or their answers as gold.
How many are dropped, and why, is written to data/processed/report.json by scripts/prepare_data.py.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from finqa.program import ProgramError, describe, execute, fmt
from finqa.scoring import close

SYSTEM_PROMPT = (
    "You answer questions about company financial reports. Use only the numbers in the report. "
    "Work the answer out step by step, one calculation per line, then finish with a final line "
    "'Answer: <number>', or 'Answer: yes' / 'Answer: no' for a yes or no question. "
    "Write the number without units or commas, to at least 3 significant digits."
)


@dataclass(frozen=True)
class Example:
    id: str
    split: str
    question: str
    context: str
    program: str
    gold: float | str
    steps: int

    def messages(self) -> list[dict[str, str]]:
        """The chat prompt, without the answer."""
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{self.context}\n\nQuestion: {self.question}"},
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def render_table(table: list[list[str]]) -> str:
    return "\n".join(" | ".join(cell.strip() for cell in row) for row in table)


def render_context(raw: dict[str, Any]) -> str:
    before = " ".join(raw["pre_text"]).strip()
    after = " ".join(raw["post_text"]).strip()
    table = render_table(raw["table"])
    parts = [before, f"Table:\n{table}" if table else "", after]
    return "\n\n".join(p for p in parts if p)


def target(ex: Example, table: list[list[str]]) -> str:
    """The SFT target: the gold program's steps with the numbers filled in, then the answer line."""
    return "\n".join(describe(ex.program, table) + [f"Answer: {fmt(ex.gold)}"])


def check(raw: dict[str, Any]) -> tuple[bool, str]:
    """Whether the gold program reproduces the stored answer, and if not, why."""
    qa = raw["qa"]
    try:
        got = execute(qa["program"], raw["table"]).answer
    except ProgramError as e:
        return False, f"program error: {e}"
    want = qa["exe_ans"]
    if isinstance(want, str) or isinstance(got, str):
        return (str(got) == str(want).strip().lower(), "yes/no mismatch")
    return (close(float(got), float(want)), "value mismatch")


def load_raw(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def build(raw: dict[str, Any], split: str) -> Example:
    qa = raw["qa"]
    gold = qa["exe_ans"]
    return Example(
        id=raw["id"],
        split=split,
        question=qa["question"].strip(),
        context=render_context(raw),
        program=qa["program"],
        gold=gold.strip().lower() if isinstance(gold, str) else float(gold),
        steps=len(execute(qa["program"], raw["table"]).values),
    )
