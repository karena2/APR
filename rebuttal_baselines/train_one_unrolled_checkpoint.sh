#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 2 ]]; then
  echo "Usage: bash rebuttal_baselines/train_one_unrolled_checkpoint.sh <B8A|B9A|B10A> <101|202|303>" >&2
  exit 2
fi

method="$1"
seed="$2"

case "$seed" in
  101|202|303) ;;
  *)
    echo "Invalid seed: $seed. Expected 101, 202, or 303." >&2
    exit 2
    ;;
esac

case "$method" in
  B8A)
    script="baselines/B8A_unrolled_raf.py"
    method_dir="custom_unrolled_af"
    method_args=(
      --init-step-size 0.25
      --train-data-weight 0.02
    )
    ;;
  B9A)
    script="baselines/B9A_unrolled_mask_pr.py"
    method_dir="fixed_mask_unrolled"
    method_args=(
      --init-step-size 0.25
      --train-data-weight 0.02
      --train-snr-db 30
    )
    ;;
  B10A)
    script="baselines/B10A_hionet_ap.py"
    method_dir="custom_unfolded_ap"
    method_args=(
      --init-step-size 1.0
      --train-data-weight 0.02
    )
    ;;
  *)
    echo "Invalid method: $method. Expected B8A, B9A, or B10A." >&2
    exit 2
    ;;
esac

output_dir="runs/rebuttal_baselines/unrolled_training_original/${method_dir}/seed_${seed}"
checkpoint="${output_dir}/checkpoint.pt"

if [[ -e "$checkpoint" ]]; then
  echo "Refusing to overwrite existing checkpoint: $checkpoint" >&2
  exit 3
fi

python "$script" \
  --data-dir data/ffhq256 \
  --train-split train \
  --train-start-index 0 \
  --max-train-samples 5000 \
  --selection-split validation \
  --selection-start-index 500 \
  --selection-max-samples 25 \
  --selection-batch-size 25 \
  --holdout-split validation \
  --holdout-start-index 600 \
  --holdout-max-samples 50 \
  --split validation \
  --start-index 500 \
  --max-samples 25 \
  --image-size 256 \
  --num-masks 1 \
  --mask-design uniform_phase \
  --snr-db 30 \
  --precision 32 \
  --device cuda \
  --seed "$seed" \
  --train-batch-size 32 \
  --train-epochs 10 \
  --train-lr 0.001 \
  --train-weight-decay 0.00001 \
  --grad-clip 1.0 \
  --num-layers 12 \
  --hidden-channels 32 \
  --unrolled-denoiser small \
  --init truncated_spectral \
  --init-power-iters 100 \
  --checkpoint "$checkpoint" \
  --save-dir "$output_dir" \
  --no-save-figures \
  "${method_args[@]}"
