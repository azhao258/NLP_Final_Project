#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
python -m unittest latent_exit.test_cpu -v
python latent_exit/run.py --smoke --output latent_exit_runs/smoke
python latent_exit/run.py --output latent_exit_runs/validation200
python latent_exit/export_results.py
