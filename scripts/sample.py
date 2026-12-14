"""Sample k answers per training question from the SFT model, then build the DPO pairs and the per-question
pass rates that GRPO uses to skip questions the SFT model always gets right.

    python scripts/sample.py --model outputs/sft/merged
    python scripts/sample.py --model outputs/smoke/sft/merged --smoke

Writes <out>/samples.jsonl, pairs.jsonl, pass_rates.json and pairs_stats.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finqa.config import ROOT, read_jsonl, write_jsonl
from finqa.data import Example
from finqa.generation import generate
from finqa.pairs import make_pairs, pass_rates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "samples"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.k, args.limit, args.max_tokens = 2, 3, 48
        args.out = str(ROOT / "outputs" / "smoke" / "samples")

    data = read_jsonl(ROOT / "data" / "processed" / "train.jsonl")
    if args.smoke:
        data.sort(key=lambda r: len(r["context"]))
    data = data[: args.limit] if args.limit else data
    examples = [Example(**{k: r[k] for k in Example.__dataclass_fields__}) for r in data]
    prompts = [ex.messages() for ex in examples]
    samples = generate(args.model, prompts, n=args.k, temperature=args.temperature, max_tokens=args.max_tokens)

    rows = [
        {"id": ex.id, "prompt": p, "gold": str(ex.gold), "samples": s}
        for ex, p, s in zip(examples, prompts, samples, strict=True)
    ]
    out = Path(args.out)
    write_jsonl(out / "samples.jsonl", rows)
    pairs, stats = make_pairs(rows)
    write_jsonl(out / "pairs.jsonl", pairs)
    (out / "pass_rates.json").write_text(json.dumps(pass_rates(rows)) + "\n")
    stats.update(k=args.k, temperature=args.temperature, model=args.model)
    (out / "pairs_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
