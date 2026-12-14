from __future__ import annotations

import pytest

from finqa.program import ProgramError, describe, execute, fmt, parse, to_number

TABLE = [
    ["", "2016", "2015"],
    ["revenue", "$ 1,200", "$ 1,000"],
    ["margin", "22% ( 22 % )", "26% ( 26 % )"],
    ["notes", "n/a", "5"],
]


def test_steps_refer_to_earlier_results():
    r = execute("subtract(5829, 5735), divide(#0, 5735)", [])
    assert r.values[0] == 94
    assert r.answer == pytest.approx(94 / 5735)


@pytest.mark.parametrize(
    "text, value",
    [("1,200", 1200.0), ("23.6%", 0.236), ("const_100", 100.0), ("const_m1", -1.0), ("-3.5", -3.5), ("abc", None)],
)
def test_numbers_follow_finqas_rules(text, value):
    assert to_number(text) == (pytest.approx(value) if value is not None else None)


def test_table_operations_read_a_named_row_and_strip_dollars_and_brackets():
    assert execute("table_sum(revenue, none)", TABLE).answer == 2200
    assert execute("table_average(margin, none)", TABLE).answer == pytest.approx(0.24)
    assert execute("table_max(margin, none)", TABLE).answer == pytest.approx(0.26)


def test_a_row_with_a_cell_that_is_not_a_number_cannot_be_used():
    with pytest.raises(ProgramError, match="not a number"):
        execute("table_max(notes, none)", TABLE)


def test_greater_answers_yes_or_no():
    assert execute("greater(5, 3)", []).answer == "yes"
    assert execute("greater(1, 3)", []).answer == "no"


@pytest.mark.parametrize(
    "program", ["", "divide(1)", "modulo(1, 2)", "divide(1, 0)", "add(#1, 2)", "table_sum(missing, none)"]
)
def test_bad_programs_raise(program):
    with pytest.raises(ProgramError):
        execute(program, TABLE) if program else parse(program)


@pytest.mark.parametrize(
    "x, text",
    [
        (0.016390, "0.01639"),
        (94.0, "94"),
        (1234.56789, "1234.5679"),
        (-0.5, "-0.5"),
        (0.0, "0"),
        (2e-05, "0.00002"),
        ("yes", "yes"),
    ],
)
def test_numbers_are_written_without_exponents_or_trailing_zeros(x, text):
    assert fmt(x) == text


def test_describe_fills_in_earlier_results():
    assert describe("subtract(5829, 5735), divide(#0, 5735)", []) == [
        "Step 1: 5829 - 5735 = 94",
        "Step 2: 94 / 5735 = 0.01639",
    ]
    assert describe("table_sum(revenue, none)", TABLE) == ["Step 1: sum of the revenue row (1200, 1000) = 2200"]
