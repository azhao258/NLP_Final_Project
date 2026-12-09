#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
test ! -e latent_two_runs/two || { echo 'Existing training directory: use documented resume command.'; exit 1; }
test ! -e latent_two_runs/validation200 || { echo 'Existing evaluation: preserve it.'; exit 1; }
python latent_two/run_checks.py
# First two real updates, then an exact checkpoint resume. Total budget stays 750.
python latent_two/train.py --pause-at 2
python latent_two/train.py --resume
python latent_two/evaluate.py
python latent_two/export_results.py
