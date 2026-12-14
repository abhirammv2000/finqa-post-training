"""Stage 2a: DPO on the SFT model's own right-vs-wrong answers (scripts/sample.py builds the pairs).

    python scripts/train_dpo.py
    python scripts/train_dpo.py --smoke

The merged SFT model is loaded and a fresh LoRA is put on it with no separate reference model. The LoRA
starts at zero, so the policy begins as the SFT model, and TRL uses the same weights with the adapter
switched off as the reference. The reference is therefore the SFT model, which is what DPO should stay close to.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset
from trl import DPOConfig, DPOTrainer

from finqa.config import ROOT, load, read_jsonl
from finqa.training import load_model, lora_config, merge, prompt_tokens, trainer_args


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "dpo.yaml"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config, args.smoke)

    model, tok = load_model(cfg["model"])
    pairs = read_jsonl(cfg["pairs"])
    # the longer answer of a pair is under 400 tokens; a pair that doesn't fit would lose the end of an answer
    kept = [p for p in pairs if prompt_tokens(tok, p["prompt"]) + 400 <= cfg["max_length"]]
    print(f"{len(kept)} pairs ({len(pairs) - len(kept)} dropped as too long)")
    if not kept:
        raise SystemExit("no pairs to train on")

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=DPOConfig(max_length=cfg["max_length"], **trainer_args(cfg)),
        train_dataset=Dataset.from_list([{k: p[k] for k in ("prompt", "chosen", "rejected")} for p in kept]),
        processing_class=tok,
        peft_config=lora_config(cfg),
    )
    result = trainer.train()

    out = Path(cfg["output_dir"])
    trainer.save_model(str(out / "adapter"))
    merge(cfg["model"], out / "adapter", out / "merged")
    run = {
        "base_model": cfg["model"],
        "pairs": len(kept),
        "dropped_too_long": len(pairs) - len(kept),
        "train_loss": result.training_loss,
        "steps": result.global_step,
        "log": [h for h in trainer.state.log_history if "loss" in h],
    }
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(json.dumps({k: v for k, v in run.items() if k != "log"}, indent=2))


if __name__ == "__main__":
    main()
