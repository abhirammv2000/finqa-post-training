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
    assert is_correct("Answer: 1.64%", 0.01639)
    assert is_correct("Answer: 1.64%", 0.01639, scale_tolerant=True)


def test_only_the_scale_tolerant_score_forgives_a_missing_percent_sign():
    assert not is_correct("Answer: 1.64", 0.01639)
    assert is_correct("Answer: 1.64", 0.01639, scale_tolerant=True)
    # gold already in percent units, model wrote the ratio
    assert is_correct("Answer: 0.235", 23.5, scale_tolerant=True)
    # the tolerance never accepts an unrelated number
    assert not is_correct("Answer: 3.28", 0.01639, scale_tolerant=True)


def test_the_headline_score_rejects_a_units_error_that_lands_on_100x():
    # seen in the SFT model: 8.5 billion / 15704 million, with the x1000 skipped and 10x wrong arithmetic
    assert not is_correct("Answer: 0.00542", 0.54126)
    assert is_correct("Answer: 0.00542", 0.54126, scale_tolerant=True)


def test_the_tight_tolerance_separates_rounding_from_slightly_wrong_arithmetic():
    assert is_correct("Answer: 0.3443", 0.34308)
    assert not is_correct("Answer: 0.3443", 0.34308, tol=0.001)
    assert is_correct("Answer: 0.3431", 0.34308, tol=0.001)


def test_zero_must_be_exact_and_signs_must_match():
    assert is_correct("Answer: 0", 0.0)
    assert not is_correct("Answer: 0.001", 0.0)
    assert not is_correct("Answer: 2.5", -2.5)


def test_yes_no_questions():
    assert is_correct("Answer: yes", "yes")
    assert not is_correct("Answer: no", "yes")
    assert not is_correct("Answer: 1", "yes")


def test_a_decimal_split_by_finqas_tokenized_spacing_is_read_whole():
    assert parse_answer("Answer: 16. 6%").value == pytest.approx(16.6)
    assert is_correct("Answer: 16. 6%", 0.166)


@pytest.mark.parametrize(
    "text, gold, ok",
    [
        ("59.1 / 98.0 * 100 = 60.3%", 0.603, True),  # the result after the last =
        ("688", 688.0, True),
        ("1356\n2220", 2220.0, True),  # the last line with a number
        ("27.5% - 27.3% = 0.2%", 0.002, True),
        ("I can't tell from the report.", 5.0, False),
    ],
)
def test_any_format_reads_answers_without_an_answer_line(text, gold, ok):
    assert is_correct(text, gold, any_format=True) is ok
    assert not is_correct(text, gold)  # the headline score still needs the answer line


def test_any_format_still_prefers_the_answer_line():
    assert is_correct("2 + 2 = 5\nAnswer: 4", 4.0, any_format=True)
