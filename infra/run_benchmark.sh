#!/usr/bin/env bash
# Run on the VM after setup_vm.sh: score larger off-the-shelf models on the FinQA test set and GSM8K with the
# same prompt, decoding and scorer as the fine-tuned models, so the question "would prompting a bigger model
# do as well?" has a measured answer.
#
# Only models that download without a Hugging Face login are used (Llama 3.x and Gemma need an approved
# account). A model that fails is logged and skipped, so one bad model does not stop the rest.
#
# When it finishes the VM stops itself after IDLE_MINUTES, so the results can be fetched first but a finished
# run never keeps the GPU billing for long.
set -uo pipefail
. .venv/bin/activate
mkdir -p outputs/.done outputs/logs
IDLE_MINUTES=${IDLE_MINUTES:-60}

run() {
  local name=$1; shift
  if [ -f "outputs/.done/$name" ]; then echo "skip $name (done)"; return; fi
  echo "=== $name  $(date -u +%H:%M:%S)"
  local start=$SECONDS
  if "$@" > "outputs/logs/$name.log" 2>&1; then
    echo "$((SECONDS - start))" > "outputs/.done/$name"
    echo "    done in $((SECONDS - start)) s"
  else
    echo "FAILED $name, see outputs/logs/$name.log"
    tail -5 "outputs/logs/$name.log"
  fi
}

while read -r name model; do
  run "bench_${name}_test"  python scripts/evaluate.py --model "$model" --name "$name" --split test
  run "bench_${name}_gsm8k" python scripts/evaluate.py --model "$model" --name "$name" --task gsm8k
done <<'EOF'
qwen2.5-3b     Qwen/Qwen2.5-3B-Instruct
phi-4-mini     microsoft/Phi-4-mini-instruct
qwen2.5-7b     Qwen/Qwen2.5-7B-Instruct
mistral-7b     mistralai/Mistral-7B-Instruct-v0.3
granite-3.3-8b ibm-granite/granite-3.3-8b-instruct
EOF

python scripts/compare.py > outputs/logs/compare.log 2>&1 && echo "compare done"
echo "benchmark finished $(date -u +%H:%M:%S); stopping the VM in $IDLE_MINUTES minutes"
sudo shutdown -h "+$IDLE_MINUTES"
