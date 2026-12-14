#!/usr/bin/env bash
# Create the training VM: g2-standard-8 (1x NVIDIA L4, 24 GB), on-demand.
#
# Cost guard: --max-run-duration makes Google stop the VM after MAX_HOURS whatever the pipeline is doing,
# so a hung run can't keep billing the GPU. STOP (not DELETE) keeps the disk and the results on it; only the
# disk is billed while stopped, and infra/delete_vm.sh removes everything.
#
# Image: torch 2.14 (pinned by vLLM 0.35) is built for CUDA 13.0, which needs NVIDIA driver 580 or newer.
set -euo pipefail

PROJECT=${PROJECT:-$(gcloud config get-value project 2>/dev/null)}
NAME=${NAME:-finqa-train}
MAX_HOURS=${MAX_HOURS:-12}
ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c"}   # L4 zones; the first with capacity wins

for zone in $ZONES; do
  echo "trying $zone"
  if gcloud compute instances create "$NAME" \
      --project "$PROJECT" --zone "$zone" \
      --machine-type g2-standard-8 \
      --accelerator type=nvidia-l4,count=1 \
      --maintenance-policy TERMINATE \
      --provisioning-model STANDARD \
      --max-run-duration "${MAX_HOURS}h" \
      --instance-termination-action STOP \
      --image-family common-cu129-ubuntu-2404-nvidia-580 \
      --image-project deeplearning-platform-release \
      --boot-disk-size 150GB --boot-disk-type pd-balanced \
      --metadata install-nvidia-driver=True; then
    echo "$zone" > "$(dirname "$0")/.zone"
    echo "created $NAME in $zone; it stops itself after $MAX_HOURS hours"
    exit 0
  fi
done
echo "no L4 capacity in $ZONES" >&2
exit 1
