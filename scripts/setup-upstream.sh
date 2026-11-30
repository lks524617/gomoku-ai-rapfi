#!/usr/bin/env bash
# Fetch the official Rapfi NNUE trainer into third_party/pytorch-nnue-trainer.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f third_party/pytorch-nnue-trainer/train.py ]]; then
  echo "Official trainer already present. Nothing to do."
  exit 0
fi

if ! command -v git >/dev/null 2>&1; then
  echo "[ERROR] git not found in PATH." >&2
  exit 1
fi

git clone --depth 1 https://github.com/dhbloo/pytorch-nnue-trainer.git \
  third_party/pytorch-nnue-trainer
echo "Done. Install dependencies:"
echo "  python -m pip install -r requirements.txt"
echo "  (cd third_party/pytorch-nnue-trainer && python -m pip install .)"
