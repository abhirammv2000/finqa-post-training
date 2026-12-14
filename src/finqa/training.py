"""Pieces the three training scripts share: loading the model, the LoRA setup, the trainer arguments,
filtering by length, and merging an adapter back into its base so vLLM can serve it."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def on_gpu() -> bool:
    import torch

    return torch.cuda.is_available()


def load_model(name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if on_gpu() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    return model, tok


def lora_config(cfg: dict[str, Any]):
    from peft import LoraConfig

    lora = cfg["lora"]
    return LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora.get("dropout", 0.05),
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )


def trainer_args(cfg: dict[str, Any]) -> dict[str, Any]:
    """The `train` section, plus what depends on the machine. Unknown keys fail loudly in the config class."""
    args = dict(cfg["train"])
    args.update(output_dir=cfg["output_dir"], report_to=[], bf16=on_gpu(), use_cpu=not on_gpu())
    return args


def prompt_tokens(tok, messages: list[dict[str, str]]) -> int:
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True)
    return len(ids["input_ids"])


def merge(base: str, adapter_dir: str | Path, out_dir: str | Path) -> Path:
    """Fold a LoRA adapter into its base model and save a plain checkpoint (bf16 on a GPU)."""
    from peft import PeftModel

    model, tok = load_model(base)
    merged = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    out = Path(out_dir)
    merged.save_pretrained(out)
    tok.save_pretrained(out)
    return out
