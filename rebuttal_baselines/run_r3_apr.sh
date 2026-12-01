#!/usr/bin/env bash
set -euo pipefail

# Reviewer-facing R3 evaluation of the frozen 30-epoch APR checkpoint.
# Both variants use validation[600:650], identical masks/noise/action seeds,
# one uniform-phase mask, 30 dB SNR, and 600 controller actions.

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-runs/rebuttal_baselines/apr_r3}"
CHECKPOINT="${CHECKPOINT:-runs/baselines/B12_agentic_selector/controller.pt}"
DATA_DIR="${DATA_DIR:-data/ffhq256}"
START_INDEX="${START_INDEX:-600}"
NUM_IMAGES="${NUM_IMAGES:-50}"
MAX_ITERS="${MAX_ITERS:-600}"

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "ERROR: missing APR checkpoint: $CHECKPOINT" >&2
  exit 1
fi

COMMON_ARGS=(
  --eval-only
  --checkpoint "$CHECKPOINT"
  --data-dir "$DATA_DIR"
  --split validation
  --start-index "$START_INDEX"
  --max-samples "$NUM_IMAGES"
  --eval-batch-size 1
  --image-size 256
  --num-masks 1
  --mask-design uniform_phase
  --snr-db 30
  --max-iters "$MAX_ITERS"
  --device cuda
  --precision 32
  --stochastic-eval-actions
  --record-compute-trajectory
  --no-save-figures
)

for seed in 101 202 303; do
  for variant in full apr_without_learned_prior; do
    save_dir="$OUTPUT_ROOT/$variant/seed_$seed"
    report="$save_dir/report.json"
    if [[ -f "$report" ]]; then
      echo "[SKIP] $variant seed=$seed already has $report"
      continue
    fi
    extra_args=()
    if [[ "$variant" == "apr_without_learned_prior" ]]; then
      extra_args=(--disable-prior-at-eval drunet_legacy --deep-prior-pretrained none)
    fi
    echo "[START] $variant seed=$seed"
    "$PYTHON_BIN" ood/seeded_b12_eval.py \
      --action-seed "$seed" \
      "${COMMON_ARGS[@]}" \
      --seed "$seed" \
      --save-dir "$save_dir" \
      "${extra_args[@]}"
    echo "[DONE] $variant seed=$seed"
  done
done

"$PYTHON_BIN" rebuttal_baselines/postprocess_apr_r3.py \
  --input-root "$OUTPUT_ROOT" \
  --output-dir rebuttal_baselines/postprocessed \
  --expected-images "$NUM_IMAGES" \
  --common-operator-evals 410

echo "APR R3 complete. Reviewer-ready values: rebuttal_baselines/postprocessed/r3_apr_values.md"
