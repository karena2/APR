#!/usr/bin/env bash
# Step 1 of the object-model change: real non-negative object (known flat phase) for every method,
# scoring v2 (magnitude and phase separately, aligned). Re-tests the current trained agent, re-runs
# the 17 baselines, re-scores every saved run, and writes real_data/runs/real_data_summary.md.
#   bash real_data/run_object_model_step1.sh        (from the repository root; resumable)
set -u
PY="${PYTHON_BIN:-python}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONIOENCODING=utf-8
echo "=== [$(date '+%F %T')] agent re-test (real_nonneg)"
[[ -f real_data/runs/real_data_trained_scratch_realnonneg/summary.json ]] || \
  "$PY" real_data/code/real_data_eval_agent.py --checkpoint real_data/runs/real_data_train_scratch/controller_best.pt \
    --object-model real_nonneg --out-dir real_data/runs/real_data_trained_scratch_realnonneg
echo "=== [$(date '+%F %T')] baselines (real_nonneg)"
"$PY" real_data/code/real_data_baselines.py --object-model real_nonneg --skip-existing
echo "=== [$(date '+%F %T')] re-score all saved runs (v2)"
"$PY" real_data/code/real_data_rescore.py
"$PY" real_data/code/real_data_report.py
echo "=== [$(date '+%F %T')] finished"
