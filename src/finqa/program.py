"""FinQA's program language: parse a gold program, run it, and write its steps out as text.

A program is a comma-separated list of steps such as `subtract(5829, 5735), divide(#0, 5735)`. `#0` is
the result of step 0. Arguments are numbers (`5829`, `23.6%`), constants (`const_100`, `const_m1`) or,
for the table operations, the name of a table row followed by `none`.

The number rules follow the FinQA authors' own executor, so the results match their `exe_ans`: commas are
dropped, a `%` divides by 100, and a table cell keeps only what comes before a `(` (cells look like
`22% ( 22 % )`). A row that has a cell that is not a number can't be used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ARITHMETIC = {"add", "subtract", "multiply", "divide", "exp", "greater"}
TABLE_OPS = {"table_max", "table_min", "table_sum", "table_average"}
SYMBOL = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "exp": "^"}

_STEP = re.compile(r"([a-z_]+)\(([^)]*)\)")


class ProgramError(ValueError):
    """The program can't be parsed or run."""


@dataclass(frozen=True)
class Step:
    op: str
    args: tuple[str, str]


def parse(program: str) -> list[Step]:
    steps = []
    for op, raw in _STEP.findall(program):
        args = tuple(a.strip() for a in raw.split(","))
        if op not in ARITHMETIC | TABLE_OPS or len(args) != 2:
            raise ProgramError(f"bad step {op}({raw})")
        steps.append(Step(op, args))  # type: ignore[arg-type]
    if not steps:
        raise ProgramError(f"no steps in {program!r}")
    return steps


def to_number(text: str) -> float | None:
    """A number as FinQA writes one, or None. `23.6%` is 0.236, `const_m1` is -1."""
    text = text.replace(",", "").strip()
    if text.startswith("const_"):
        text = text[len("const_"):]
        return -1.0 if text == "m1" else float(text)
    try:
        return float(text)
    except ValueError:
        pass
    if "%" in text:
        try:
            return float(text.replace("%", "").strip()) / 100.0
        except ValueError:
            return None
    return None


def row_numbers(row: list[str]) -> list[float] | None:
    """The numbers in a table row after its name, or None if any cell isn't one."""
    out = []
    for cell in row[1:]:
        value = to_number(cell.replace("$", "").split("(")[0].strip())
        if value is None:
            return None
        out.append(value)
    return out


def find_row(table: list[list[str]], name: str) -> list[float]:
    for row in table:
        if row and row[0].strip() == name.strip():
            values = row_numbers(row)
            if values is None:
                raise ProgramError(f"row {name!r} has a cell that is not a number")
            return values
    raise ProgramError(f"no row named {name!r}")


@dataclass(frozen=True)
class Result:
    """What each step produced, and the final answer: a float, or 'yes'/'no' for `greater`."""

    values: list[float | str]

    @property
    def answer(self) -> float | str:
        return self.values[-1]


def execute(program: str, table: list[list[str]]) -> Result:
    values: list[float | str] = []

    def arg(text: str) -> float:
        if re.fullmatch(r"#\d+", text):
            i = int(text[1:])
            if i >= len(values) or isinstance(values[i], str):
                raise ProgramError(f"{text} refers to a missing or yes/no step")
            return values[i]  # type: ignore[return-value]
        value = to_number(text)
        if value is None:
            raise ProgramError(f"not a number: {text!r}")
        return value

    for step in parse(program):
        if step.op in TABLE_OPS:
            row = find_row(table, step.args[0])
            if not row:
                raise ProgramError(f"row {step.args[0]!r} is empty")
            fn = {"table_max": max, "table_min": min, "table_sum": sum}.get(step.op)
            values.append(fn(row) if fn else sum(row) / len(row))
            continue
        a, b = arg(step.args[0]), arg(step.args[1])
        if step.op == "add":
            values.append(a + b)
        elif step.op == "subtract":
            values.append(a - b)
        elif step.op == "multiply":
            values.append(a * b)
        elif step.op == "divide":
            if b == 0:
                raise ProgramError("division by zero")
            values.append(a / b)
        elif step.op == "exp":
            values.append(a**b)
        else:  # greater
            values.append("yes" if a > b else "no")
    return Result(values)


def fmt(x: float | str) -> str:
    """A number written the way the model should write it: no exponent, up to 4 significant digits
    after the point for small values, no trailing zeros."""
    if isinstance(x, str):
        return x
    if x == 0:
        return "0"
    if abs(x) >= 1:
        text = f"{x:.4f}"
    else:
        # keep 4 significant digits: 0.016390 -> 0.01639
        decimals = 4 - 1 - int(f"{abs(x):e}".split("e")[1])
        text = f"{x:.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def describe(program: str, table: list[list[str]]) -> list[str]:
    """The program as working a reader can follow, one line per step, with the numbers filled in."""
    steps = parse(program)
    result = execute(program, table)
    lines = []
    for i, (step, value) in enumerate(zip(steps, result.values, strict=True), start=1):
        if step.op in TABLE_OPS:
            row = find_row(table, step.args[0])
            how = {"table_max": "largest", "table_min": "smallest", "table_sum": "sum", "table_average": "average"}
            nums = ", ".join(fmt(v) for v in row)
            lines.append(f"Step {i}: {how[step.op]} of the {step.args[0]} row ({nums}) = {fmt(value)}")
            continue
        shown = []
        for a in step.args:
            if re.fullmatch(r"#\d+", a):
                shown.append(fmt(result.values[int(a[1:])]))
            else:
                shown.append(fmt(to_number(a)))  # type: ignore[arg-type]
        if step.op == "greater":
            lines.append(f"Step {i}: is {shown[0]} greater than {shown[1]}? {value}")
        else:
            lines.append(f"Step {i}: {shown[0]} {SYMBOL[step.op]} {shown[1]} = {fmt(value)}")
    return lines
