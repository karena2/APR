#!/usr/bin/env bash
# Retraining with longer training rollouts (100 iterations instead of 24), everything else as in
# run_train_v2.sh: paper formulation, real non-negative object model, fine flat-phase targets, noise
# model from left-out frames, +-4 % brightness, rpi_adam step x0.03, Unrolled RAF original data term.
# With 24-iteration rollouts, later epochs drifted toward the RPI action, which helps the first
# iterations but not the 600-iteration result. Batch 64 (rollouts are ~4x longer); about 20,500 training
# iterations in total, as in v2. Then: test the best checkpoint, re-score, rebuild the summary table.
#   bash real_data/run_train_v3.sh        (from the repository root)
set -u
PY="${PYTHON_BIN:-python}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONIOENCODING=utf-8
OUT=real_data/runs/real_data_train_v3_h100
echo "=== [$(date '+%F %T')] training (horizon 100)"
"$PY" real_data/code/real_data_train_agent.py --horizon 100 --batch-size 64 --samples-per-epoch 2048 --epochs 10 \
  --out-dir "$OUT"
echo "=== [$(date '+%F %T')] test of the best checkpoint"
"$PY" real_data/code/real_data_eval_agent.py --checkpoint "$OUT/controller_best.pt" \
  --out-dir real_data/runs/real_data_trained_v3_h100
"$PY" real_data/code/real_data_rescore.py
"$PY" real_data/code/real_data_report.py
echo "=== [$(date '+%F %T')] finished"
