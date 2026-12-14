"""Turn the result files into the comparison table, with a paired test for each step of the pipeline.

    python scripts/compare.py

Reads results/<task>_<split>_<name>.json for the models in ORDER and writes results/summary.md and
results/summary.json. Each paired test compares two models on the same questions (exact McNemar), so a gain
is only called real when p < 0.05.
"""

from __future__ import annotations

import json
from pathlib import Path

from finqa.config import ROOT
from finqa.stats import mcnemar_exact

ORDER = ["base", "sft", "dpo", "grpo"]
# larger models used as they are, with the same prompt and scorer (infra/run_benchmark.sh)
OTHERS = ["qwen2.5-3b", "phi-4-mini", "qwen2.5-7b", "mistral-7b", "granite-3.3-8b"]
COMPARE = [("base", "sft"), ("sft", "dpo"), ("sft", "grpo"), ("dpo", "grpo")]
# the exported model (GRPO, chosen on dev) against each larger model
COMPARE += [("grpo", other) for other in OTHERS]


def load(results: Path, task: str, split: str) -> dict[str, dict]:
    out = {}
    for name in ORDER + OTHERS:
        path = results / f"{task}_{split}_{name}.json"
        if path.exists():
            out[name] = json.loads(path.read_text())
    return out


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def table(task: str, split: str, runs: dict[str, dict]) -> tuple[list[str], list[dict]]:
    lines = [f"### {task} {split}", ""]
    lines += ["| Model | Accuracy | 95% CI | Within 0.1% | Scale-tolerant | Any format | Answer line |"
              " Right answer, wrong working |",
              "|---|---|---|---|---|---|---|---|"]
    for name, r in runs.items():
        s = r["summary"]
        lo, hi = s["accuracy_ci95"]
        lines.append(f"| {name} | {pct(s['accuracy'])} | {pct(lo)} to {pct(hi)} | "
                     f"{pct(s['accuracy_tol_0.1pct'])} | {pct(s['accuracy_scale_tolerant'])} | "
                     f"{pct(s.get('accuracy_any_format', float('nan')))} | "
                     f"{pct(s['answer_line_rate'])} | {pct(s['right_answer_wrong_working'])} |")
    tests = []
    for a, b in COMPARE:
        if a in runs and b in runs:
            ids_a = [o["id"] for o in runs[a]["outcomes"]]
            ids_b = [o["id"] for o in runs[b]["outcomes"]]
            if ids_a != ids_b:
                raise SystemExit(f"{a} and {b} were scored on different questions")
            res = mcnemar_exact(*([o["correct"] for o in runs[n]["outcomes"]] for n in (a, b)))
            # the larger models write percentages as percents (14.46 for a gold of 0.1446), which the strict
            # score counts as wrong, so they are also compared on the scale-tolerant score
            tol = mcnemar_exact(*([o["correct_scale_tolerant"] for o in runs[n]["outcomes"]] for n in (a, b)))
            tests.append({"task": task, "split": split, "a": a, "b": b, **res,
                          "scale_tolerant": {k: tol[k] for k in ("only_a", "only_b", "p_value")}})
    if tests:
        lines += ["", "| Pair | Only first right | Only second right | p (exact McNemar) |"
                  " Scale-tolerant: only first, only second, p |", "|---|---|---|---|---|"]
        lines += [f"| {t['a']} vs {t['b']} | {t['only_a']} | {t['only_b']} | {t['p_value']:.3g} | "
                  f"{t['scale_tolerant']['only_a']}, {t['scale_tolerant']['only_b']}, "
                  f"{t['scale_tolerant']['p_value']:.3g} |" for t in tests]
    return lines + [""], tests


def main() -> None:
    results = ROOT / "results"
    md, all_tests = ["# Results", ""], []
    for task, split in [("finqa", "test"), ("finqa", "dev"), ("gsm8k", "test")]:
        runs = load(results, task, split)
        if runs:
            lines, tests = table(task, split, runs)
            md += lines
            all_tests += tests
    (results / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (results / "summary.json").write_text(json.dumps(all_tests, indent=2) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
