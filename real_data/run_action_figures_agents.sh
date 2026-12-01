#!/usr/bin/env bash
# Whole-test action figures (600 iterations) of the other agent configurations; random switching and the
# baselines are reused from the second agent v4 run (same seeds). Figures: real_data/runs/figures/*_600_<tag>.png
#   bash real_data/run_action_figures_agents.sh        (from the repository root)
set -u
PY="${PYTHON_BIN:-python}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONIOENCODING=utf-8
COMMON=(--iterations 600 --trace-all --trace-ssim --reuse-from real_data_budget600_v4 --band none)
fig() {  # tag, label, checkpoint (relative to real_data/runs), extra arguments
  echo "=== [$(date '+%F %T')] $2"
  "$PY" real_data/code/real_data_budget_figures.py "${COMMON[@]}" --tag "$1" --agent-label "$2" \
    --agent-checkpoint "$3" "${@:4}" > "real_data/runs/logs/actions_$1_600.log" 2>&1
  echo "exit $?"; tail -n 3 "real_data/runs/logs/actions_$1_600.log"
}
fig firstfrozen "First agent frozen (B)" ../checkpoints/B12_controller.pt --allowed-solvers amplitude_flow unrolled_raf
fig firstft "First agent fine-tuned (D)" real_data_train_first_agent_ft/controller_best.pt
fig v2 "Second agent v2" real_data_train_v2/controller_best.pt
fig v3 "Second agent v3" real_data_train_v3_h100/controller_best.pt
fig v3e10 "Second agent v3, epoch 10" real_data_train_v3_h100/controller_epoch_010.pt
echo "=== [$(date '+%F %T')] finished"
