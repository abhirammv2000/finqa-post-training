# FinQA post-training: SFT, DPO and GRPO on a small open model

Post-training Qwen2.5-1.5B-Instruct to answer numeric questions about company financial reports
([FinQA](https://github.com/czyssrs/FinQA): earnings-report text and tables, 1 to 6 calculation steps
per question). Each stage is measured against the one before it on held-out data:

```
base model -> SFT (LoRA) -> DPO   (preference pairs from the model's own right and wrong answers)
                         -> GRPO  (reinforcement learning, reward checked by code)
```

**Status:** the pipeline is built and tested end to end on a CPU with a 0.5B model. The GPU run has not
happened yet, so there are no results to report.

## Why these choices

- **FinQA, because its answers can be checked by code.** 98% of answers are numbers, so the RL reward is
  "is the final number right", with no reward model to fool and no paid judge.
- **Qwen2.5-1.5B-Instruct**, Apache 2.0. Small enough for all three stages on one 24 GB GPU, and a plain
  instruction model with no reasoning RL of its own, so any gain can be credited to this pipeline.
- **SFT targets come from the gold programs, not a teacher model.** FinQA stores each answer's
  calculation as a program (`subtract(5829, 5735), divide(#0, 5735)`). `src/finqa/program.py` runs it and
  writes the working out (`Step 1: 5829 - 5735 = 94`), so every training target is exact and free.
- **DPO pairs are on-policy and judged by code.** The SFT model answers each training question 4 times;
  a right answer is `chosen`, a wrong one `rejected`.
- **GRPO skips questions the SFT model always gets right.** Every answer would get the same reward, so the
  group advantage is zero and the step teaches nothing.

## What the data checks found

- Running all 8,281 gold programs reproduces the stored answer for all but 13. Eleven are tiny ratios
  that FinQA rounded to 5 decimals (2e-05 for 1.7e-05), mostly from programs that divide by the same
  number twice. Two come from a table with two rows of the same name. All 13 are dropped and listed in
  `data/processed/report.json`, which CI rebuilds and compares.
- The gold answers mix scales: a percentage is usually stored as a ratio (0.0164), sometimes already
  multiplied by 100. So two scores are reported: strict, and scale-tolerant, which also accepts the
  same number at 100x or 1/100x and nothing else (`src/finqa/scoring.py`).
- Prompts are 1,075 tokens at the median, and 3,335 at most (train). A 4,096-token window fits every test
  question with room for a 512-token answer, so nothing is cut from the test set.

## How results will be judged

- Greedy decoding, the same prompt for every model, test set scored once per model at the end. Every
  choice (the GRPO checkpoint, which model to export) is made on dev.
- 95% bootstrap intervals, and an exact McNemar test for each pair of models on the same questions, so a
  gain is only claimed when p < 0.05.
- GSM8K (500 problems) for general reasoning lost to fine-tuning.
- A right answer with wrong working: `src/finqa/arithmetic.py` re-does every `a op b = c` line, since a
  reward on the final answer alone could teach the model to land on it by luck.

## Running it

```bash
pip install -r requirements-dev.txt && pip install -e . --no-deps
pytest                                  # unit tests, no model needed
bash scripts/download_data.sh           # FinQA, checked against data/raw/SHA256SUMS
python scripts/prepare_data.py

# every stage on a CPU with Qwen2.5-0.5B and a few examples (needs torch, transformers, trl, peft, datasets)
python scripts/train_sft.py --smoke
python scripts/sample.py --model outputs/smoke/sft/merged --smoke
python scripts/train_dpo.py --smoke
python scripts/train_grpo.py --smoke
```

The real run is on one NVIDIA L4 (GCP g2-standard-8):

```bash
bash infra/create_vm.sh        # stops itself after 12 hours whatever happens
bash infra/vm.sh push
# on the VM: cd finqa && bash infra/setup_vm.sh && tmux new 'bash infra/run_pipeline.sh'
bash infra/vm.sh fetch
bash infra/vm.sh delete
```

`requirements-gpu.lock` is the exact package set pip resolved on Linux for vLLM 0.35.0 and TRL 1.20.0.

## Layout

| Path | What it is |
|---|---|
| `src/finqa/program.py` | FinQA's program language: parse, run, write out the steps |
| `src/finqa/scoring.py` | reads the final answer and scores it, strict and scale-tolerant |
| `src/finqa/rewards.py` | the GRPO rewards: correctness and answer format |
| `src/finqa/pairs.py` | DPO pairs and per-question pass rates |
| `src/finqa/arithmetic.py` | the audit for right answers with wrong working |
| `src/finqa/stats.py` | bootstrap intervals and the McNemar test |
| `scripts/` | prepare, train (SFT, DPO, GRPO), sample, evaluate, select a checkpoint, compare |
| `configs/` | one YAML per stage, each with a `smoke` section for the CPU run |
| `infra/` | the GCP VM, its setup, the pipeline and the GGUF export |

FinQA is MIT licensed (Chen et al., 2021, `data/raw/LICENSE.finqa`). This repository is MIT licensed.
