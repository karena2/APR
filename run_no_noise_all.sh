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

run B0 baselines/B0_truncated_spectral.py \
  --save-dir runs/baselines/no_noise/B0_truncated_spectral \
  --snr-db 300

run B1A baselines/B1A_null_ap.py \
  --save-dir runs/baselines/no_noise/B1A_null_ap \
  --snr-db 300

run B2A baselines/B2A_twf.py \
  --save-dir runs/baselines/no_noise/B2A_twf \
  --snr-db 300

run B3A baselines/B3A_spectral_raf.py \
  --save-dir runs/baselines/no_noise/B3A_spectral_raf \
  --snr-db 300

run B4A baselines/B4A_robust_tv.py \
  --save-dir runs/baselines/no_noise/B4A_robust_tv \
  --snr-db 300

run B5A baselines/B5A_phasemax.py \
  --save-dir runs/baselines/no_noise/B5A_phasemax \
  --snr-db 300

run B6 baselines/B6_difffpr.py \
  --save-dir runs/baselines/no_noise/B6_difffpr \
  --snr-db 300

run B7A baselines/B7A_on_red.py \
  --save-dir runs/baselines/no_noise/B7A_on_red \
  --snr-db 300
