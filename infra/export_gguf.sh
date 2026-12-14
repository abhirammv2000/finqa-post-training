#!/usr/bin/env bash
# Run on the VM: convert the model with the best dev accuracy to GGUF (8-bit) so it runs on a laptop CPU in
# Ollama. Only llama.cpp's Python converter is used, nothing is compiled.
set -euo pipefail
. .venv/bin/activate

best=$(python - <<'EOF'
import json
scores = {m: json.load(open(f"results/finqa_dev_{m}.json"))["summary"]["accuracy"] for m in ("sft", "dpo", "grpo")}
print(max(scores, key=scores.get))
EOF
)
echo "best on dev: $best"

[ -d outputs/llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp outputs/llama.cpp
git -C outputs/llama.cpp rev-parse HEAD > outputs/gguf_converter_commit.txt
# not llama.cpp's requirements file: it pins a CPU torch that would replace the CUDA one. The converter only
# needs its own bundled gguf package and sentencepiece; torch, transformers and numpy are already installed.
pip install -q sentencepiece
mkdir -p outputs/gguf
PYTHONPATH=outputs/llama.cpp/gguf-py python outputs/llama.cpp/convert_hf_to_gguf.py "outputs/$best/merged" --outtype q8_0 --outfile "outputs/gguf/finqa-$best-q8_0.gguf"
echo "$best" > outputs/gguf/MODEL
ls -la outputs/gguf
