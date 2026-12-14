from __future__ import annotations

import pytest

from finqa.scoring import has_answer_line, is_correct, parse_answer


@pytest.mark.parametrize(
    "text, value, percent",
    [
        ("Step 1: ...\nAnswer: 0.0164", 0.0164, False),
        ("Answer: 1.64%", 1.64, True),
        ("Answer: $1,234.5 million", 1234.5, False),
        ("Answer: -2.5", -2.5, False),
        ("Answer: (2.5)", -2.5, False),
        ("Answer: −2.5", -2.5, False),
        ("**Answer:** 7", 7.0, False),
        ("Answer: yes", "yes", False),
        ("Answer: No.", "no", False),
        ("Answer: 3\nwait\nAnswer: 4", 4.0, False),
    ],
)
def test_the_last_answer_line_is_read(text, value, percent):
    p = parse_answer(text)
    assert p.value == pytest.approx(value) if isinstance(value, float) else p.value == value
    assert p.percent is percent


@pytest.mark.parametrize("text", ["The answer is 5", "Answer: unknown", ""])
def test_no_usable_answer_line_is_wrong(text):
    assert not has_answer_line(text)
    assert not is_correct(text, 5.0)


def test_rounding_to_about_three_significant_digits_is_accepted_and_more_is_not():
    gold = 0.016390
    assert is_correct("Answer: 0.0164", gold)
    assert not is_correct("Answer: 0.016", gold)  # 2.4% off
    assert not is_correct("Answer: 0.02", gold)


def test_a_percent_sign_is_read_as_a_percentage_in_both_scores():
    assert is_correct("Answer: 1.64%", 0.01639, scale_tolerant=False)
    assert is_correct("Answer: 1.64%", 0.01639)


def test_only_the_scale_tolerant_score_forgives_a_missing_percent_sign():
    assert not is_correct("Answer: 1.64", 0.01639, scale_tolerant=False)
    assert is_correct("Answer: 1.64", 0.01639)
    # gold already in percent units, model wrote the ratio
    assert is_correct("Answer: 0.235", 23.5)
    # the tolerance never accepts a different number
    assert not is_correct("Answer: 3.28", 0.01639)


def test_zero_must_be_exact_and_signs_must_match():
    assert is_correct("Answer: 0", 0.0)
    assert not is_correct("Answer: 0.001", 0.0)
    assert not is_correct("Answer: 2.5", -2.5)


def test_yes_no_questions():
    assert is_correct("Answer: yes", "yes")
    assert not is_correct("Answer: no", "yes")
    assert not is_correct("Answer: 1", "yes")
