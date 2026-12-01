#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-ablations/runs/r3_open_loop_binary_j_seed0}"

"$PYTHON_BIN" ablations/code/run_agent_ablation_suite.py \
  --output-root "$OUTPUT_ROOT" \
  --seed 0 \
  --train-samples 10000 \
  --train-batch-size 128 \
  --val-samples 10 \
  --eval-samples 20 \
  --eval-batch-size 1 \
  --train-num-masks 4 \
  --train-mask-design uniform_phase \
  --eval-num-masks 1 \
  --eval-mask-design binary_j \
  --skip-existing \
  --experiments \
    A9_learned_open_loop_schedule

"$PYTHON_BIN" ablations/code/postprocess_r3_open_loop_20.py \
  --a9-root "$OUTPUT_ROOT"

echo "A9 output: $OUTPUT_ROOT"
echo "Pair against: ablations/karen/L4_train_L1_eval_binary_j/A0_full_agent_retrained/evaluation_600/per_sample.csv"
