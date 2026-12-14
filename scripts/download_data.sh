#!/usr/bin/env bash
# Download FinQA (github.com/czyssrs/FinQA, MIT licensed) into data/raw.
set -euo pipefail
cd "$(dirname "$0")/../data/raw"
base=https://raw.githubusercontent.com/czyssrs/FinQA/main
for split in train dev test; do
  curl -sSfL -o "$split.json" "$base/dataset/$split.json"
done
curl -sSfL -o LICENSE.finqa "$base/LICENSE"
# the results in this repo were produced from these exact files
sha256sum -c SHA256SUMS
