#!/usr/bin/env bash
# DiffFPR (released-code DDPM, frozen FFHQ checkpoint) on the Table 2 columns that were missing,
# with exactly the column-1 protocol (difffpr_cdp_ddpm_table2_col1_manifest.json) except the
# sensing condition. First N test images of each dataset (default 20). Column 1 is re-run on the
# same images as a consistency check against its 500-image value (33.58 dB).
#
#   bash rebuttal_baselines/run_difffpr_table2_missing.sh            # 20 images
#   NUM_IMAGES=500 bash rebuttal_baselines/run_difffpr_table2_missing.sh
#
# Conditions whose report.json already exists are skipped.
set -u

PYTHON_BIN="${PYTHON_BIN:-python}"
NUM_IMAGES="${NUM_IMAGES:-20}"
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
export PYTHONIOENCODING=utf-8
out_root="runs/rebuttal_baselines/difffpr_cdp_ddpm_table2_missing${NUM_IMAGES}"

common=(baselines/B6F_difffpr_cdp.py --split validation --image-size 256 --start-index 0
        --max-samples "$NUM_IMAGES" --seed 0 --precision 32 --device cuda
        --sampling-mode released_code_ddpm --diffusion-steps 1000 --inner-raar-steps 1
        --raar-beta 0.75 --eps 1e-8 --log-every 100 --no-save-figures
        --checkpoint weights/rebuttal/ffhq_10m.pt)
conditions=(
  "c1_ffhq_uniform_L1_30dB|--data-dir data/ffhq256 --mask-design uniform_phase --num-masks 1 --snr-db 30"
  "c2_ffhq_uniform_L1_25dB|--data-dir data/ffhq256 --mask-design uniform_phase --num-masks 1 --snr-db 25"
  "c3_ffhq_binary_L1_30dB|--data-dir data/ffhq256 --mask-design binary_j --num-masks 1 --snr-db 30"
  "c4_ffhq_gaussian_L1_30dB|--data-dir data/ffhq256 --mask-design gaussian --num-masks 1 --snr-db 30"
  "c5_ffhq_uniform_L2_30dB|--data-dir data/ffhq256 --mask-design uniform_phase --num-masks 2 --snr-db 30"
  "c6_ffhq_uniform_L4_30dB|--data-dir data/ffhq256 --mask-design uniform_phase --num-masks 4 --snr-db 30"
  "c7_bsds500_uniform_L1_30dB|--data-dir data/BSDS500 --mask-design uniform_phase --num-masks 1 --snr-db 30"
)

status=()
for cond in "${conditions[@]}"; do
  name="${cond%%|*}"
  read -r -a extra <<< "${cond#*|}"
  save_dir="$out_root/$name"
  if [[ -f "$save_dir/report.json" ]]; then
    status+=("$name: skipped (exists)")
    continue
  fi
  echo "=== [$(date '+%F %T')] start $name"
  if "$PYTHON_BIN" "${common[@]}" "${extra[@]}" --save-dir "$save_dir"; then
    status+=("$name: ok")
  else
    status+=("$name: FAILED")
  fi
  echo "=== [$(date '+%F %T')] end $name"
done
echo "=== summary"
printf '%s\n' "${status[@]}"
