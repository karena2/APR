#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-ablations/runs/reviewer_missing_seed0}"

"$PYTHON_BIN" ablations/code/run_agent_ablation_suite.py \
  --output-root "$OUTPUT_ROOT" \
  --seed 0 \
  --train-samples 10000 \
  --train-batch-size 128 \
  --val-samples 10 \
  --eval-samples 500 \
  --eval-batch-size 1 \
  --skip-existing \
  --experiments \
    A0_full_B12_reference \
    A0_full_10epoch_reference \
    A1_fixed_solver_unrolled_raf \
    A2_fixed_likelihood_amplitude \
    A3_fixed_prior_drunet \
    A4_fixed_hyperparameters \
    A9_learned_open_loop_schedule

"$PYTHON_BIN" ablations/code/postprocess_missing_reviewer_controls.py \
  --input-root "$OUTPUT_ROOT" \
  --output-dir ablations/postprocessed \
  --expected-images 500

echo "Reviewer controls complete: ablations/postprocessed/missing_reviewer_controls.md"
