"""Stage 2b: GRPO from the SFT model, with rewards checked by code (src/finqa/rewards.py).

    python scripts/train_grpo.py
    python scripts/train_grpo.py --smoke

For each prompt the model writes num_generations answers. Each answer's advantage is its reward minus the
group's mean, so only questions where the answers differ teach anything. Questions the SFT model got right
in every sample (scripts/sample.py) are skipped for that reason. Questions it always got wrong are kept:
eight tries at a higher temperature may find a right answer that four did not.

Checkpoints are saved every save_steps; scripts/select_checkpoint.py picks one on dev, never on test.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from finqa import rewards
from finqa.config import ROOT, load, read_jsonl
from finqa.data import Example
from finqa.training import load_model, lora_config, prompt_tokens, trainer_args


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "grpo.yaml"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config, args.smoke)

    model, tok = load_model(cfg["model"])
    rates_path = Path(cfg["pass_rates"])
    rates = json.loads(rates_path.read_text()) if rates_path.exists() else {}

    data = read_jsonl(ROOT / "data" / "processed" / "train.jsonl")
    if cfg["smoke"]:
        data.sort(key=lambda r: len(r["context"]))
    counts = {"train": len(data), "always_right": 0, "too_long": 0}
    rows = []
    for r in data:
        if rates.get(r["id"]) == 1.0:
            counts["always_right"] += 1
            continue
        ex = Example(**{k: r[k] for k in Example.__dataclass_fields__})
        if prompt_tokens(tok, ex.messages()) > cfg["max_prompt_tokens"]:
            counts["too_long"] += 1
            continue
        rows.append({"prompt": ex.messages(), "gold": str(ex.gold)})
    if not cfg["smoke"]:
        random.Random(0).shuffle(rows)
    rows = rows[: cfg["max_prompts"]]
    counts["used"] = len(rows)
    print(counts)

    weights = cfg["rewards"]
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[rewards.correctness, rewards.precision, rewards.answer_format],
        args=GRPOConfig(
            reward_weights=[weights["correctness"], weights["precision"], weights["answer_format"]],
            **trainer_args(cfg),
        ),
        train_dataset=Dataset.from_list(rows),
        processing_class=tok,
        peft_config=lora_config(cfg),
    )
    result = trainer.train()

    out = Path(cfg["output_dir"])
    trainer.save_model(str(out / "adapter"))
    run = {
        "base_model": cfg["model"],
        "prompts": counts,
        "train_loss": result.training_loss,
        "steps": result.global_step,
        "log": trainer.state.log_history,
    }
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(json.dumps({k: v for k, v in run.items() if k != "log"}, indent=2))


if __name__ == "__main__":
    main()
