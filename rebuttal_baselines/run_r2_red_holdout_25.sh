#!/usr/bin/env bash
set -euo pipefail

for seed in 101 202 303; do
  python rebuttal_baselines/run_isolated_baseline.py \
    --script baselines/B7A_on_red.py \
    --start-index 600 \
    --max-samples 20 \
    --chunk-size 20 \
    --save-dir "runs/rebuttal_baselines/converged_red/holdout/red_cdp_off/seed_${seed}" \
    -- \
    --data-dir data/ffhq256 \
    --split validation \
    --image-size 256 \
    --num-masks 1 \
    --mask-design uniform_phase \
    --snr-db 30 \
    --precision 32 \
    --device cuda \
    --seed "${seed}" \
    --max-iters 25 \
    --step-size 0.2 \
    --prior-strength 0 \
    --prior-every 1 \
    --deep-prior-pretrained none \
    --prior-domain phase \
    --online-batch-frac 0.5 \
    --init truncated_spectral \
    --log-every 1 \
    --no-save-figures

  python rebuttal_baselines/run_isolated_baseline.py \
    --script baselines/B7A_on_red.py \
    --start-index 600 \
    --max-samples 20 \
    --chunk-size 20 \
    --save-dir "runs/rebuttal_baselines/converged_red/holdout/red_cdp_on/seed_${seed}" \
    -- \
    --data-dir data/ffhq256 \
    --split validation \
    --image-size 256 \
    --num-masks 1 \
    --mask-design uniform_phase \
    --snr-db 30 \
    --precision 32 \
    --device cuda \
    --seed "${seed}" \
    --max-iters 25 \
    --step-size 0.2 \
    --prior-strength 0.2 \
    --prior-every 1 \
    --deep-prior-pretrained weights/rebuttal/drunet_deepinv_gray_finetune_26k.pth \
    --prior-domain phase \
    --online-batch-frac 0.5 \
    --init truncated_spectral \
    --log-every 1 \
    --no-save-figures
done

echo "Completed paired RED holdout at the validation-selected 25-iteration horizon."
