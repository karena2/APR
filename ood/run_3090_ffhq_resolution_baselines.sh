#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

python_bin="${PYTHON_BIN:-python}"
gpu_id="${GPU_ID:-0}"

exec "$python_bin" ood/run_ffhq_resolution_baselines.py \
  --ffhq-dir data/ffhq256 \
  --apr-root runs/ood/b12/minimal \
  --output runs/ood/baselines/ffhq20_resolution \
  --num-images 20 \
  --chunk-size 5 \
  --resolutions 256 512 \
  --methods twf online_red_prior upr_irwf unfolded_ap \
  --gpu "$gpu_id"
