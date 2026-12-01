#!/usr/bin/env bash
# Short checks on the existing second-agent runs (v2, v3), run next to the C/D/E trainings:
#   1. brightness-scale diagnostic: v3 epochs 2 and 10 at 600 iterations, reward PSNR with and without a
#      fitted scale, and the scale itself (synthetic targets);
#   2. v3 epoch 10 ("fast agent") and the selected checkpoints at 100 iterations on the test frames;
#   3. epoch selection on synthetic targets only, for v2 and v3 (epochs 1-10).
#   bash real_data/run_checks_v3.sh        (from the repository root)
set -u
PY="${PYTHON_BIN:-python}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONIOENCODING=utf-8
R=real_data/runs
echo "=== [$(date '+%F %T')] 1. brightness-scale diagnostic"
"$PY" real_data/code/real_data_reward_check.py --run $R/real_data_train_v3_h100 --epochs 2 10 --budgets 600 \
  --skip-real --out $R/real_data_train_v3_h100/reward_check_scale.json
echo "=== [$(date '+%F %T')] 2. test frames at 100 iterations"
"$PY" real_data/code/real_data_eval_agent.py --checkpoint $R/real_data_train_v3_h100/controller_epoch_010.pt \
  --out-dir $R/real_data_trained_v3_epoch10
"$PY" real_data/code/real_data_eval_agent.py --checkpoint $R/real_data_train_v3_h100/controller_epoch_010.pt \
  --iterations 100 --out-dir $R/real_data_trained_v3_epoch10_K100
"$PY" real_data/code/real_data_eval_agent.py --checkpoint $R/real_data_train_v3_h100/controller_best.pt \
  --iterations 100 --out-dir $R/real_data_trained_v3_h100_K100
"$PY" real_data/code/real_data_eval_agent.py --checkpoint $R/real_data_train_v2/controller_best.pt \
  --iterations 100 --out-dir $R/real_data_trained_v2_realnonneg_K100
"$PY" real_data/code/real_data_rescore.py
"$PY" real_data/code/real_data_report.py > /dev/null
echo "=== [$(date '+%F %T')] 3. epoch selection on synthetic targets"
"$PY" real_data/code/real_data_select_synthetic.py --run $R/real_data_train_v2 --epochs 1 2 3 4 5 6 7 8 9 10
"$PY" real_data/code/real_data_select_synthetic.py --run $R/real_data_train_v3_h100 --epochs 1 2 3 4 5 6 7 8 9 10
echo "=== [$(date '+%F %T')] finished"
