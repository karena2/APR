#!/usr/bin/env bash
# Step 3: retrain the agent (paper formulation) with the corrected setup, then test it.
#   - real non-negative object model (known flat phase), flat-phase targets in the "fine" style
#     (matched to the real star), chrome 3-10 %, glass non-uniformity;
#   - noise model measured on frames left out of the calibration (real_data_noise_fit.py),
#     +-4 % per-object brightness variation;
#   - rpi_adam learning rate = 0.03 x step control; Unrolled RAF keeps its original data term.
# Then: test on the 10 held-out frames, re-score every run (scoring v2) and rebuild the summary table.
#   bash real_data/run_train_v2.sh        (from the repository root)
set -u
PY="${PYTHON_BIN:-python}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONIOENCODING=utf-8
OUT=real_data/runs/real_data_train_v2
echo "=== [$(date '+%F %T')] training"
"$PY" real_data/code/real_data_train_agent.py --epochs 20 --samples-per-epoch 4096 --out-dir "$OUT"
echo "=== [$(date '+%F %T')] test of the best checkpoint"
"$PY" real_data/code/real_data_eval_agent.py --checkpoint "$OUT/controller_best.pt" \
  --out-dir real_data/runs/real_data_trained_v2_realnonneg
"$PY" real_data/code/real_data_rescore.py
"$PY" real_data/code/real_data_report.py
echo "=== [$(date '+%F %T')] finished"
