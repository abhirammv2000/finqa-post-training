# FinQA post-training: SFT, DPO and GRPO on a small open model

Post-training Qwen2.5-1.5B-Instruct to answer numeric questions about company financial reports
([FinQA](https://github.com/czyssrs/FinQA): earnings-report text and tables, 1 to 6 calculation steps
per question). Each stage is measured against the one before it on held-out data:

```
base model -> SFT (LoRA) -> DPO   (preference pairs from the model's own right and wrong answers)
                         -> GRPO  (reinforcement learning, reward checked by code)
```

## Results

FinQA test set, 1,145 questions, greedy decoding, each model scored once. Accuracy means the final number
is within 1% of the gold answer as written (strict scale).

| Model | Accuracy | 95% CI | Within 0.1% | GSM8K (500) |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 4.3% | 3.1% to 5.5% | 2.8% | 48.0% |
| + SFT (LoRA) | 66.4% | 63.7% to 69.2% | 38.2% | 27.2% |
| + SFT, then DPO | 67.4% | 64.7% to 70.1% | 38.4% | 27.6% |
| + SFT, then GRPO | 67.3% | 64.6% to 70.0% | 38.2% | 29.2% |

Exact McNemar tests on the same test questions:

| Pair | Only the first right | Only the second right | p |
|---|---|---|---|
| base vs SFT | 4 | 715 | 8e-207 |
| SFT vs DPO | 5 | 17 | 0.017 |
| SFT vs GRPO | 23 | 34 | 0.19 |
| DPO vs GRPO | 23 | 22 | 1.0 |

What this says:

- **SFT does almost all the work: 4.3% to 66.4%.** Some of the base model's low score is format (it ends
  with an `Answer:` line only 41% of the time; reading its last number instead gives 14.0%), but most of it
  is wrong numbers. SFT also took the share of right answers with wrong working from 40% to 0.1%.
- **DPO adds a small, real gain: +1.0 point, p = 0.017.** It fixed 17 test questions and broke 5. The
  preference signal was weak by design (beta 0.1, learning rate 5e-6, one pass over 2,080 pairs), and the
  reward margin was still only 0.04 at the end.
- **GRPO did not beat SFT on test.** It was 2.0 points up on dev (p = 0.02), but dev also chose its
  checkpoint (250 of 300), so that number is optimistic, and on test the gain is 0.9 points with p = 0.19.
  During training its reward did rise on its own questions (right to 1%: 0.65 to 0.73; exact to 0.1%: 0.27
  to 0.32, first vs last 50 steps), so it learned the training questions without moving the held-out ones.
- **The precision reward did not make the arithmetic exact.** About 4 in 10 of every fine-tuned model's
  right answers are only right to 1%: the model picks the right numbers and operations, then does the
  division roughly (median error 0.33%). Within-0.1% accuracy stayed at 38% through DPO and GRPO.
- **Fine-tuning cost general maths: GSM8K 48.0% to 27.2%** (p = 3e-12). The model learned FinQA's terse
  style (median answer 69 characters vs 565 for the base model) and applies it everywhere, so it writes two
  short steps and stops: for "Seattle has 20 sheep, Charleston 4 times as many, Toulouse twice Charleston;
  how many in total?" it answers 160, not 260. GRPO won back 2 points (p = 0.08, not significant).
- **By number of steps (test):** SFT 71.8% on 1-step questions, 64.2% on 2-step, 34.5% on 3 or more;
  GRPO 73.7%, 63.5%, 36.9%.

### Against larger models used as they are

Would prompting a bigger model do as well? Five open models, 2x to 5x the size, were scored on the same test
questions with the same prompt, greedy decoding and scorer (`infra/run_benchmark.sh`). Llama 3.x was left
out because it needs an approved Hugging Face account.

| Model | FinQA, strict | FinQA, scale-tolerant | GSM8K |
|---|---|---|---|
| Qwen2.5-1.5B + SFT, then GRPO (this repo) | **67.3%** | **69.1%** | 29.2% |
| Granite 3.3 8B Instruct | 43.3% | 62.8% | 86.4% |
| Phi-4-mini Instruct (3.8B) | 41.6% | 54.6% | **87.2%** |
| Qwen2.5-7B Instruct | 25.9% | 48.4% | 73.8% |
| Mistral 7B Instruct v0.3 | 39.6% | 42.0% | 56.0% |
| Qwen2.5-3B Instruct | 30.8% | 41.9% | 81.2% |

- **The strict score is unfair to these models, so the scale-tolerant one is the comparison to read.** They
  write a percentage as a percent (`Answer: 14.464` for a gold answer of 0.14464), and FinQA mostly stores
  ratios. Of Qwen2.5-7B's 257 answers that pass only with scale tolerance, all 257 are the gold value times
  100. The fine-tuned model learned FinQA's convention in training, so on the strict score it wins partly
  on format.
- **On the fair score the fine-tuned 1.5B model still beats all five,** each with p < 0.001 (exact
  McNemar on the same questions). The closest is Granite 8B: 69.1% against 62.8%, with the fine-tuned model
  alone right on 183 questions and Granite alone on 111.
- **The price is general maths.** Every larger model is between 56% and 87% on GSM8K; the fine-tuned model
  is at 29%. It is a specialist: better at this one task than models five times its size, and much worse
  outside it.

The full tables, with dev, the scale-tolerant and any-format scores and the arithmetic audit, are in
`results/summary.md`. Every model answer is in `results/completions/`.

The run took about 9 hours on one NVIDIA L4: SFT 2.2 h, sampling for DPO 15 min, DPO 40 min, GRPO 4.6 h,
checkpoint selection 16 min, and about 2 min per evaluation.

### What the spot checks changed

Reading right and wrong answers next to their gold values, before trusting the numbers, changed the
scoring twice:

- The headline was first scale-tolerant (accept the number at 100x or 1/100x, since FinQA's gold answers
  mix ratios and percentages). It passed 0.00542 for a gold of 0.54126: a calculation that skipped a
  x1000 and then got the division wrong. Of 15 SFT dev answers that passed only through the tolerance,
  about 11 were genuine percent-vs-ratio mix-ups and 4 were wrong either way, and numbers alone can't tell
  them apart. So the headline, the DPO pairs and the GRPO reward use the strict score; the lenient one is
  still reported.
- The 1% tolerance was hiding rough arithmetic (247 of 597 right SFT dev answers were off by 0.1% to 1%).
  That added the within-0.1% column and a precision term in the GRPO reward, which did not help (above).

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
- **GRPO rewards are checked by code:** right to 1% (1.0), exact to 0.1% (0.5), and one answer line at the
  end (0.2). It skips questions the SFT model always gets exactly right, since every answer would get the
  same reward, the group advantage would be zero and the step would teach nothing.

## What the data checks found

- Running all 8,281 gold programs reproduces the stored answer for all but 13. Eleven are tiny ratios
  that FinQA rounded to 5 decimals (2e-05 for 1.7e-05), mostly from programs that divide by the same
  number twice. Two come from a table with two rows of the same name. All 13 are dropped and listed in
  `data/processed/report.json`, which CI rebuilds and compares.
- The gold answers mix scales: a percentage is usually stored as a ratio (0.0164), sometimes already
  multiplied by 100. The headline is strict (a trailing % divides by 100, nothing else); a scale-tolerant
  score that also accepts 100x or 1/100x is reported beside it (`src/finqa/scoring.py`).
- Prompts are 1,075 tokens at the median, and 3,335 at most (train). A 4,096-token window fits every test
  question with room for a 512-token answer, so nothing is cut from the test set.

## How results are judged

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
# on the VM: cd finqa && bash infra/setup_vm.sh, then start the run as a service so it survives logouts:
#   sudo systemd-run --unit finqa --uid $(id -u) --gid $(id -g) --working-directory=$PWD --setenv=HOME=$HOME \
#     bash -c 'bash infra/run_pipeline.sh > outputs/pipeline.log 2>&1'
# (infra/run_benchmark.sh the same way for the larger-model comparison)
bash infra/vm.sh fetch
bash infra/vm.sh delete
```

`requirements-gpu.lock` is the exact package set pip resolved on Linux for vLLM 0.35.0 and TRL 1.20.0.

## Layout

| Path | What it is |
|---|---|
| `src/finqa/program.py` | FinQA's program language: parse, run, write out the steps |
| `src/finqa/scoring.py` | reads the final answer and scores it (strict, scale-tolerant, any format) |
| `src/finqa/rewards.py` | the GRPO rewards: correctness, precision and answer format |
| `src/finqa/pairs.py` | DPO pairs and per-question pass rates |
| `src/finqa/arithmetic.py` | the audit for right answers with wrong working |
| `src/finqa/stats.py` | bootstrap intervals and the McNemar test |
| `scripts/` | prepare, train (SFT, DPO, GRPO), sample, evaluate, select a checkpoint, compare |
| `configs/` | one YAML per stage, each with a `smoke` section for the CPU run |
| `infra/` | the GCP VM, its setup, the pipeline and the GGUF export |
| `results/` | every score, every model answer, and `summary.md` |

FinQA is MIT licensed (Chen et al., 2021, `data/raw/LICENSE.finqa`). This repository is MIT licensed.
