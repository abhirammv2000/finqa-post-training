"""Stage 1: supervised fine-tuning (LoRA) on the worked steps built from the gold programs.

    python scripts/train_sft.py              # real run (GPU)
    python scripts/train_sft.py --smoke      # 0.5B model, 8 examples, 2 steps, on a CPU

Loss is on the answer only (TRL's default for prompt/completion data), not on the long report in the prompt.
Writes the adapter to <output_dir>/adapter, the merged model to <output_dir>/merged and run.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from finqa.config import ROOT, load, read_jsonl
from finqa.data import Example
from finqa.training import load_model, lora_config, merge, prompt_tokens, trainer_args


def rows(path: Path, tok, max_length: int, limit: int | None, shortest: bool) -> tuple[list[dict], int]:
    data = read_jsonl(path)
    if shortest:  # smoke runs take the shortest prompts so they fit a small max_length
        data.sort(key=lambda r: len(r["context"]))
    out, dropped = [], 0
    for r in data:
        ex = Example(**{k: r[k] for k in Example.__dataclass_fields__})
        prompt = ex.messages()
        # the answer is at most ~180 tokens; 200 leaves room for the chat template's closing tokens
        if prompt_tokens(tok, prompt) + 200 > max_length:
            dropped += 1
            continue
        out.append({"prompt": prompt, "completion": [{"role": "assistant", "content": r["target"]}]})
        if limit and len(out) >= limit:
            break
    return out, dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "sft.yaml"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config, args.smoke)

    model, tok = load_model(cfg["model"])
    processed = ROOT / "data" / "processed"
    train, dropped = rows(processed / "train.jsonl", tok, cfg["max_length"], cfg.get("limit"), cfg["smoke"])
    dev, _ = rows(processed / "dev.jsonl", tok, cfg["max_length"], cfg["eval_examples"], cfg["smoke"])
    print(f"train {len(train)} examples ({dropped} dropped as too long), eval {len(dev)}")

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(max_length=cfg["max_length"], **trainer_args(cfg)),
        train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(dev),
        processing_class=tok,
        peft_config=lora_config(cfg),
    )
    result = trainer.train()

    out = Path(cfg["output_dir"])
    trainer.save_model(str(out / "adapter"))
    merge(cfg["model"], out / "adapter", out / "merged")
    run = {
        "base_model": cfg["model"],
        "train_examples": len(train),
        "dropped_too_long": dropped,
        "train_loss": result.training_loss,
        "steps": result.global_step,
        "log": [h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h],
    }
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(json.dumps({k: v for k, v in run.items() if k != "log"}, indent=2))


if __name__ == "__main__":
    main()
