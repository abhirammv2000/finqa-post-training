"""Pick a GRPO checkpoint on dev accuracy, never on test, and merge it into <run>/merged.

    python scripts/select_checkpoint.py --run outputs/grpo --base outputs/sft/merged

Every checkpoint-N/ in the run (plus the final adapter/) is merged and scored on the dev split with the same
greedy evaluation as scripts/evaluate.py. The best one is copied to <run>/merged, and every score goes to
<run>/selection.json so the choice can be checked.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from finqa.config import ROOT
from finqa.training import merge


def step_of(path: Path) -> int:
    m = re.search(r"checkpoint-(\d+)", path.name)
    return int(m.group(1)) if m else 10**9  # the final adapter sorts last


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--limit", type=int, help="score on the first N dev questions only (smoke runs)")
    args = ap.parse_args()

    run = Path(args.run)
    candidates = sorted([p for p in run.glob("checkpoint-*") if p.is_dir()], key=step_of)
    if (run / "adapter").exists():
        candidates.append(run / "adapter")
    scores = []
    for cand in candidates:
        merged = run / "candidates" / cand.name
        merge(args.base, cand, merged)
        name = f"{run.name}-{cand.name}"
        cmd = [sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--model", str(merged), "--name", name,
               "--split", "dev", "--out", str(run / "dev_results")]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        subprocess.run(cmd, check=True)
        summary = json.loads((run / "dev_results" / f"finqa_dev_{name}.json").read_text())["summary"]
        scores.append({"checkpoint": cand.name, "dev_accuracy": summary["accuracy"],
                       "answer_line_rate": summary["answer_line_rate"]})
        print(scores[-1])

    # highest dev accuracy; on a tie, the earlier checkpoint (less drift from SFT)
    best = max(scores, key=lambda s: (s["dev_accuracy"], -step_of(Path(s["checkpoint"]))))
    if (run / "merged").exists():
        shutil.rmtree(run / "merged")
    shutil.copytree(run / "candidates" / best["checkpoint"], run / "merged")
    (run / "selection.json").write_text(json.dumps({"chosen": best, "all": scores}, indent=2) + "\n")
    print("chose", best)


if __name__ == "__main__":
    main()
