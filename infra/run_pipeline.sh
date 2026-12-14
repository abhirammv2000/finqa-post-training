#!/usr/bin/env bash
# Run on the VM, from the repo root, inside tmux: the whole pipeline, one stage after another.
#
# Each stage writes outputs/.done/<stage> when it finishes, so after a crash or a stop the script can be run
# again and picks up at the first unfinished stage. Logs go to outputs/logs/<stage>.log.
#
# Test discipline: dev is used for every choice (the GRPO checkpoint, which model to export). Test is scored
# once per final model, at the end.
set -euo pipefail
. .venv/bin/activate
mkdir -p outputs/.done outputs/logs
BASE=Qwen/Qwen2.5-1.5B-Instruct

stage() {
  local name=$1; shift
  if [ -f "outputs/.done/$name" ]; then echo "skip $name (done)"; return; fi
  echo "=== $name  $(date -u +%H:%M:%S)"
  local start=$SECONDS
  "$@" > "outputs/logs/$name.log" 2>&1 || { echo "FAILED $name, see outputs/logs/$name.log"; tail -30 "outputs/logs/$name.log"; exit 1; }
  echo "$((SECONDS - start))" > "outputs/.done/$name"
  echo "    done in $((SECONDS - start)) s"
}

stage eval_base_dev   python scripts/evaluate.py --model $BASE --name base --split dev
stage train_sft       python scripts/train_sft.py
stage eval_sft_dev    python scripts/evaluate.py --model outputs/sft/merged --name sft --split dev
stage sample          python scripts/sample.py --model outputs/sft/merged
stage pairs           python scripts/sample.py --pairs-only
stage train_dpo       python scripts/train_dpo.py
stage eval_dpo_dev    python scripts/evaluate.py --model outputs/dpo/merged --name dpo --split dev
stage train_grpo      python scripts/train_grpo.py
stage select_grpo     python scripts/select_checkpoint.py --run outputs/grpo --base outputs/sft/merged
stage eval_grpo_dev   python scripts/evaluate.py --model outputs/grpo/merged --name grpo --split dev

# final scores: test once per model, and GSM8K for lost general skill
for m in base sft dpo grpo; do
  model=$([ $m = base ] && echo $BASE || echo outputs/$m/merged)
  stage eval_${m}_test  python scripts/evaluate.py --model "$model" --name $m --split test
  stage eval_${m}_gsm8k python scripts/evaluate.py --model "$model" --name $m --task gsm8k
done
stage compare         python scripts/compare.py
stage export_gguf     bash infra/export_gguf.sh
echo "pipeline finished $(date -u +%H:%M:%S)"
