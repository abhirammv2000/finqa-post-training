"""Generate answers for many prompts: vLLM on a GPU, plain transformers on a CPU.

Evaluation and DPO sampling both come through here. The CPU path exists only so the smoke runs can test
every script without a GPU; it is far too slow for real use.
"""

from __future__ import annotations

from typing import Any


def generate(
    model: str,
    prompts: list[list[dict[str, str]]],
    n: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 512,
    seed: int = 0,
    backend: str = "auto",
    max_model_len: int = 4096,
) -> list[list[str]]:
    """For each chat prompt, n completions."""
    if backend == "auto":
        import torch

        backend = "vllm" if torch.cuda.is_available() else "hf"
    if backend == "vllm":
        return _vllm(model, prompts, n, temperature, max_tokens, seed, max_model_len)
    return _hf(model, prompts, n, temperature, max_tokens, seed)


def _vllm(model, prompts, n, temperature, max_tokens, seed, max_model_len) -> list[list[str]]:
    import os

    # choosing the backend asked torch about CUDA, which starts CUDA in this process. vLLM then forks its engine
    # process by default, and CUDA can't be started again in a forked child, so make it spawn a fresh one
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, dtype="bfloat16", max_model_len=max_model_len, seed=seed, gpu_memory_utilization=0.85)
    params = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens, seed=seed)
    outputs = llm.chat(prompts, params, use_tqdm=True)
    return [[o.text for o in out.outputs] for out in outputs]


def _hf(model, prompts, n, temperature, max_tokens, seed) -> list[list[str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model)
    lm = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32)
    lm.eval()
    results: list[list[str]] = []
    for messages in prompts:
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        kwargs: dict[str, Any] = {"max_new_tokens": max_tokens, "num_return_sequences": n}
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature)
        else:
            kwargs.update(do_sample=False)
        with torch.no_grad():
            out = lm.generate(**ids, **kwargs, pad_token_id=tok.eos_token_id)
        start = ids["input_ids"].shape[1]
        results.append([tok.decode(seq[start:], skip_special_tokens=True) for seq in out])
    return results
