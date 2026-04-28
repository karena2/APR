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

run B0 baselines/B0_truncated_spectral_clean.py \
  --save-dir runs/baselines/no_noise/B0_truncated_spectral_clean \
  --snr-db 300

run B1 baselines/B1_null_ap_clean.py \
  --save-dir runs/baselines/no_noise/B1_null_ap_clean \
  --snr-db 300

run B2 baselines/B2_twf_clean.py \
  --save-dir runs/baselines/no_noise/B2_twf_clean \
  --snr-db 300

run B3 baselines/B3_raf_clean.py \
  --save-dir runs/baselines/no_noise/B3_raf_clean \
  --snr-db 300

run B4 baselines/B4_robust_tv_clean.py \
  --save-dir runs/baselines/no_noise/B4_robust_tv_clean \
  --snr-db 300

run B5 baselines/B5_poisson_tv_clean.py \
  --save-dir runs/baselines/no_noise/B5_poisson_tv_clean \
  --photon-budget 10000 \
  --background 0

run B6 baselines/B6_pnp_poisson_gaussian_clean.py \
  --save-dir runs/baselines/no_noise/B6_pnp_poisson_gaussian_clean \
  --photon-budget 10000 \
  --poisson-gaussian-read-noise-var 0 \
  --poisson-gaussian-background 0

run B7 baselines/B7_phasemax_clean.py \
  --save-dir runs/baselines/no_noise/B7_phasemax_clean \
  --snr-db 300

run B8 baselines/B8_difffpr_clean.py \
  --save-dir runs/baselines/no_noise/B8_difffpr_clean \
  --snr-db 300

run B9 baselines/B9_on_red_clean.py \
  --save-dir runs/baselines/no_noise/B9_on_red_clean \
  --snr-db 300
