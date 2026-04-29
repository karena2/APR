#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/enmartz/Projects/colab/nonlinear-agentic/Agentic-Nonlinear"
PY="/home/enmartz/anaconda3/envs/pt29/bin/python"

run() {
  local name="$1"
  shift
  echo
  echo "=== Running ${name} ==="
  "$PY" "$@"
  echo "=== ${name} done ==="
}

cd "$ROOT"

run B0 baselines/B0_deep_unrolled_init.py \
  --save-dir runs/baselines/no_noise/B0_deep_unrolled_init \
  --snr-db 300

run B1 baselines/B1_null_ap.py \
  --save-dir runs/baselines/no_noise/B1_null_ap \
  --snr-db 300

run B2 baselines/B2_twf.py \
  --save-dir runs/baselines/no_noise/B2_twf \
  --snr-db 300

run B3 baselines/B3_raf.py \
  --save-dir runs/baselines/no_noise/B3_raf \
  --snr-db 300

run B4 baselines/B4_robust_tv.py \
  --save-dir runs/baselines/no_noise/B4_robust_tv \
  --snr-db 300

run B5 baselines/B5_phasemax.py \
  --save-dir runs/baselines/no_noise/B5_phasemax \
  --snr-db 300

run B6 baselines/B6_difffpr.py \
  --save-dir runs/baselines/no_noise/B6_difffpr \
  --snr-db 300

run B7 baselines/B7_on_red.py \
  --save-dir runs/baselines/no_noise/B7_on_red \
  --snr-db 300
