#!/usr/bin/env bash
# Run on your machine: copy the repo to the VM, fetch results back, check status, or delete the VM.
#
#   bash infra/vm.sh push      # copy the code (not data, venv or outputs) to the VM
#   bash infra/vm.sh status    # which stages are done, and the GPU
#   bash infra/vm.sh fetch     # results/, run logs, adapters and the GGUF back into this repo
#   bash infra/vm.sh delete    # delete the VM and its disk (everything not fetched is lost)
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${NAME:-finqa-train}
ZONE=${ZONE:-$(cat infra/.zone)}
# a fresh, throwaway VM: accept its host key instead of stopping at an interactive prompt
OPTS=(--zone "$ZONE" --quiet --strict-host-key-checking=no)
ssh_() { gcloud compute ssh "$NAME" "${OPTS[@]}" --command "$1"; }

case "${1:-}" in
  push)
    git archive --format=tar.gz -o /tmp/finqa-code.tar.gz HEAD
    gcloud compute scp /tmp/finqa-code.tar.gz "$NAME:finqa-code.tar.gz" "${OPTS[@]}"
    ssh_ "mkdir -p finqa && tar -xzf finqa-code.tar.gz -C finqa"
    ;;
  status)
    ssh_ "cd finqa && ls outputs/.done 2>/dev/null; tail -3 outputs/logs/*.log 2>/dev/null | tail -20; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv"
    ;;
  fetch)
    ssh_ "cd finqa && tar -czf ~/finqa-results.tar.gz results outputs/logs outputs/*/run.json outputs/grpo/selection.json outputs/samples/pairs_stats.json outputs/*/adapter outputs/gguf 2>/dev/null || true"
    gcloud compute scp "$NAME:finqa-results.tar.gz" /tmp/ "${OPTS[@]}"
    mkdir -p outputs && tar -xzf /tmp/finqa-results.tar.gz
    ls results
    ;;
  delete)
    gcloud compute instances delete "$NAME" --zone "$ZONE" --quiet
    ;;
  *) echo "usage: $0 push|status|fetch|delete" >&2; exit 2 ;;
esac
