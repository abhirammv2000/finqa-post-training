#!/usr/bin/env bash
# Run on the VM, from the repo root, once: install the pinned GPU stack and prepare the data.
set -euo pipefail

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python3 --version

sudo apt-get update -qq && # python3-dev: Triton compiles a small C stub against Python.h the first time vLLM runs a kernel
sudo apt-get install -y -qq python3-venv python3-dev build-essential git >/dev/null
python3 -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
# the exact set pip resolved for vllm 0.35.0 + trl 1.20.0 on Linux, so the VM can't drift from what was tested
pip install -q -r requirements-gpu.lock
pip install -q -e . --no-deps

python - <<'EOF'
import torch, vllm, trl, transformers, peft
assert torch.cuda.is_available(), "no GPU visible to torch"
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
print("vllm", vllm.__version__, "trl", trl.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
EOF

bash scripts/download_data.sh
python scripts/prepare_data.py
