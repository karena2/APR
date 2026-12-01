#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

python ood/run_imagenet_baselines.py \
  --imagenet-dir data/ood_imagenet100 \
  --output runs/ood/baselines/imagenet20 \
  --apr-root runs/ood/b12/minimal \
  --num-images 20 \
  --chunk-size 5 \
  --gpu "${CUDA_DEVICE:-0}"
