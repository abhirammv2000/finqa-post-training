"""The parts of DPO and GRPO that decide what the model learns: the rewards, the pairs, the arithmetic audit
and the statistics used to compare models."""

from __future__ import annotations

import pytest

from finqa import arithmetic, rewards
from finqa.config import load
from finqa.pairs import make_pairs, pass_rates
from finqa.stats import bootstrap_ci, mcnemar_exact


def msg(text):
    # TRL passes a chat completion as a list of messages
    return [{"role": "assistant", "content": text}]


def test_correctness_reward_reads_chat_completions_and_text_gold():
    out = rewards.correctness(
        [msg("Step 1: 94 / 5735 = 0.01639\nAnswer: 0.0164"), msg("Answer: 0.5"), "Answer: yes"],
        gold=["0.01639", "0.01639", "yes"],
    )
    assert out == [1.0, 0.0, 1.0]


@pytest.mark.parametrize(
    "text, ok",
    [
        ("Step 1: 2 + 2 = 4\nAnswer: 4", True),
        ("Answer: 4\n\n", True),
        ("Answer: 4\nThat is the total.", False),  # the answer line must be last
        ("Answer: 3\nAnswer: 4", False),  # one answer line, not a hedge
        ("The total is 4", False),
    ],
)
def test_format_reward_wants_exactly_one_answer_line_at_the_end(text, ok):
    assert rewards.answer_format([msg(text)]) == [1.0 if ok else 0.0]


def rows(*samples_per_question):
    return [
        {"id": f"q{i}", "prompt": [{"role": "user", "content": "q"}], "gold": "4", "samples": list(s)}
        for i, s in enumerate(samples_per_question)
    ]


def test_pairs_need_one_right_and_one_wrong_sample():
    pairs, stats = make_pairs(rows(["Answer: 4", "Answer: 5"], ["Answer: 4", "Answer: 4"], ["Answer: 1", "no answer"]))
    assert [p["id"] for p in pairs] == ["q0"]
    assert pairs[0]["chosen"][0]["content"] == "Answer: 4"
    assert pairs[0]["rejected"][0]["content"] == "Answer: 5"
    assert stats == {"questions": 3, "all_right": 1, "all_wrong": 1, "pairs": 1, "rejected_without_answer_line": 0}


def test_pass_rates_mark_questions_with_nothing_left_to_learn():
    assert pass_rates(rows(["Answer: 4", "Answer: 4"], ["Answer: 4", "Answer: 2"])) == {"q0": 1.0, "q1": 0.5}


def test_arithmetic_audit_finds_a_wrong_line_and_skips_prose():
    good = arithmetic.check("Step 1: 5829 - 5735 = 94\nStep 2: 94 / 5735 = 0.01639\nAnswer: 0.01639")
    assert (good.checked, good.wrong) == (2, 0)
    bad = arithmetic.check("Step 1: 5829 - 5735 = 104\nso about 2 percent\nAnswer: 0.018")
    assert (bad.checked, bad.wrong) == (1, 1)
    assert arithmetic.check("Step 1: 1,200 * 2 = 2,400").consistent
    assert arithmetic.check("12% * 2 = 24%").consistent


def test_bootstrap_interval_contains_the_mean_and_narrows_with_more_data():
    lo, hi = bootstrap_ci([1, 0] * 50)
    assert lo < 0.5 < hi
    lo2, hi2 = bootstrap_ci([1, 0] * 500)
    assert hi2 - lo2 < hi - lo


def test_mcnemar_uses_only_the_questions_where_models_disagree():
    a = [1] * 50 + [0] * 50
    assert mcnemar_exact(a, a)["p_value"] == 1.0
    b = [1] * 50 + [1] * 15 + [0] * 35  # b fixes 15, breaks none
    r = mcnemar_exact(a, b)
    assert (r["only_a"], r["only_b"]) == (0, 15)
    assert r["p_value"] < 0.001
    with pytest.raises(ValueError):
        mcnemar_exact([1], [1, 0])


@pytest.mark.parametrize("stage", ["sft", "dpo", "grpo"])
def test_smoke_overrides_merge_into_the_config(stage):
    full = load(f"configs/{stage}.yaml")
    smoke = load(f"configs/{stage}.yaml", smoke=True)
    assert smoke["smoke"] and not full["smoke"]
    assert smoke["output_dir"].startswith("outputs/smoke/")
    # a nested override changes only the keys it names
    assert smoke["train"]["seed"] == full["train"]["seed"]
    assert smoke["lora"]["dropout"] == full["lora"]["dropout"]


def test_precision_reward_separates_exact_answers_from_rough_ones():
    gold = ["0.34308", "0.34308", "0"]
    out = rewards.precision([msg("Answer: 0.3431"), msg("Answer: 0.3443"), msg("Answer: 0")], gold=gold)
    assert out == [1.0, 0.0, 1.0]
    assert rewards.correctness([msg("Answer: 0.3443")], gold=["0.34308"]) == [1.0]


def test_pass_rates_count_only_exact_answers():
    rows = [{"id": "a", "gold": "0.34308", "samples": ["Answer: 0.3431", "Answer: 0.3443"]}]
    assert pass_rates(rows) == {"a": 0.5}
