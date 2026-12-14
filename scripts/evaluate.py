"""Score a model on FinQA (dev or test) or on GSM8K (the check for lost general skill).

    python scripts/evaluate.py --model Qwen/Qwen2.5-1.5B-Instruct --name base --split dev
    python scripts/evaluate.py --model outputs/sft/merged --name sft --task gsm8k

Greedy decoding, the same prompt for every model. Writes results/<task>_<split>_<name>.json (the summary and
every question's outcome, which scripts/compare.py pairs up across models) and the raw completions to
results/completions/.
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path
from typing import Any

from finqa import arithmetic
from finqa.config import ROOT, read_jsonl, write_jsonl
from finqa.data import Example
from finqa.generation import generate
from finqa.program import parse
from finqa.scoring import has_answer_line, is_correct
from finqa.stats import bootstrap_ci

GSM8K_PROMPT = (
    "Solve the math problem. Work it out step by step, one calculation per line, then finish with a final "
    "line 'Answer: <number>'. Write the number without units or commas."
)
GSM8K_SIZE = 500  # the first 500 test problems, the same ones for every model


def finqa_items(split: str, limit: int | None) -> list[dict[str, Any]]:
    rows = read_jsonl(ROOT / "data" / "processed" / f"{split}.jsonl", limit)
    items = []
    for r in rows:
        ex = Example(**{k: r[k] for k in Example.__dataclass_fields__})
        ops = sorted({s.op for s in parse(ex.program)})
        items.append({"id": ex.id, "prompt": ex.messages(), "gold": ex.gold, "steps": ex.steps, "ops": ops})
    return items


def gsm8k_items(limit: int | None) -> list[dict[str, Any]]:
    from datasets import load_dataset

    data = load_dataset("openai/gsm8k", "main", split="test").select(range(limit or GSM8K_SIZE))
    items = []
    for i, r in enumerate(data):
        gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        prompt = [{"role": "system", "content": GSM8K_PROMPT}, {"role": "user", "content": r["question"]}]
        items.append({"id": f"gsm8k-{i}", "prompt": prompt, "gold": gold, "steps": None, "ops": []})
    return items


def rate(xs: list[int]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = [r["correct"] for r in rows]
    lo, hi = bootstrap_ci(correct)
    right = [r for r in rows if r["correct"]]
    checked = [r for r in right if r["arith_checked"] > 0]
    out: dict[str, Any] = {
        "n": len(rows),
        "accuracy": rate(correct),
        "accuracy_ci95": [round(lo, 4), round(hi, 4)],
        "accuracy_scale_tolerant": rate([r["correct_scale_tolerant"] for r in rows]),
        # the same as accuracy but within 0.1% instead of 1%: how much of the score is approximate arithmetic
        "accuracy_tol_0.1pct": rate([r["correct_tol_0.1pct"] for r in rows]),
        # also reads answers given without the answer line: how much of the score is format
        "accuracy_any_format": rate([r["correct_any_format"] for r in rows]),
        "answer_line_rate": rate([r["has_answer"] for r in rows]),
        "median_completion_chars": sorted(len(r["completion"]) for r in rows)[len(rows) // 2],
        # a right answer whose written arithmetic has a wrong line: the thing to watch for after RL
        "right_answer_wrong_working": rate([r["arith_wrong"] > 0 for r in checked]),
        "right_answers_with_checkable_working": len(checked),
    }
    by_steps = collections.defaultdict(list)
    by_op = collections.defaultdict(list)
    for r in rows:
        if r["steps"] is not None:
            by_steps[min(r["steps"], 3)].append(r["correct"])
        for op in r["ops"]:
            by_op[op].append(r["correct"])
    if by_steps:
        out["by_steps"] = {
            ("3+" if k == 3 else str(k)): {"n": len(v), "accuracy": rate(v)} for k, v in sorted(by_steps.items())
        }
        out["by_op"] = {k: {"n": len(v), "accuracy": rate(v)} for k, v in sorted(by_op.items())}
    return out


def score(item: dict[str, Any], text: str) -> dict[str, Any]:
    arith = arithmetic.check(text)
    return {
        "id": item["id"],
        "correct": int(is_correct(text, item["gold"])),
        "correct_scale_tolerant": int(is_correct(text, item["gold"], scale_tolerant=True)),
        "correct_tol_0.1pct": int(is_correct(text, item["gold"], tol=0.001)),
        "correct_any_format": int(is_correct(text, item["gold"], any_format=True)),
        "has_answer": int(has_answer_line(text)),
        "arith_checked": arith.checked,
        "arith_wrong": arith.wrong,
        "steps": item["steps"],
        "ops": item["ops"],
        "completion": text,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--task", choices=["finqa", "gsm8k"], default="finqa")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--rescore", action="store_true",
                    help="score the saved completions again instead of generating (after a scorer change)")
    args = ap.parse_args()

    items = finqa_items(args.split, args.limit) if args.task == "finqa" else gsm8k_items(args.limit)
    split = args.split if args.task == "finqa" else "test"
    tag = f"{args.task}_{split}_{args.name}"
    out = Path(args.out)
    if args.rescore:
        saved = {r["id"]: r["completion"] for r in read_jsonl(out / "completions" / f"{tag}.jsonl")}
        items = [i for i in items if i["id"] in saved]
        completions = [[saved[i["id"]]] for i in items]
        seconds = json.loads((out / f"{tag}.json").read_text())["summary"]["seconds"]
    else:
        started = time.time()
        prompts = [i["prompt"] for i in items]
        completions = generate(args.model, prompts, max_tokens=args.max_tokens, backend=args.backend)
        seconds = time.time() - started

    rows = [score(item, text) for item, (text,) in zip(items, completions, strict=True)]

    summary = {"model": args.model, "name": args.name, "task": args.task, "split": split,
               "seconds": round(seconds, 1), **summarize(rows)}
    out.mkdir(parents=True, exist_ok=True)
    outcomes = [{k: v for k, v in r.items() if k != "completion"} for r in rows]
    (out / f"{tag}.json").write_text(json.dumps({"summary": summary, "outcomes": outcomes}, indent=1) + "\n")
    write_jsonl(out / "completions" / f"{tag}.jsonl", [{"id": r["id"], "completion": r["completion"]} for r in rows])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

