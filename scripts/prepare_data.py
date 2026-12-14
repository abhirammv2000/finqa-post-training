"""Check every gold program, keep the examples whose program reproduces the stored answer, and write
data/processed/{train,dev,test}.jsonl plus report.json (what was dropped and why).

    python scripts/prepare_data.py

Every row carries `target`, the answer built from the gold program. Only train targets are trained on; dev
targets give the SFT eval loss, and test targets are never used.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

from finqa.data import build, check, load_raw, target

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict] = {}
    for split in ("train", "dev", "test"):
        kept, reasons = [], collections.Counter()
        examples = []
        for raw in load_raw(RAW / f"{split}.json"):
            ok, why = check(raw)
            if not ok:
                reasons[why.split(":")[0]] += 1
                examples.append({"id": raw["id"], "dropped": why})
                continue
            ex = build(raw, split)
            row = ex.to_dict()
            row["target"] = target(ex, raw["table"])
            kept.append(row)
        with (OUT / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for row in kept:
                f.write(json.dumps(row) + "\n")
        total = len(kept) + sum(reasons.values())
        report[split] = {
            "total": total,
            "kept": len(kept),
            "dropped": dict(reasons),
            "dropped_ids": [e["id"] for e in examples],
            "steps": dict(sorted(collections.Counter(r["steps"] for r in kept).items())),
            "yes_no": sum(isinstance(r["gold"], str) for r in kept),
        }
        print(f"{split}: kept {len(kept)} of {total}, dropped {dict(reasons)}")
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
