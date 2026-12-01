#!/usr/bin/env bash
# DiffFPR (released-code DDPM, frozen FFHQ checkpoint) on Table 2 columns 2-7 with all 500 test
# images, exactly the column-1 protocol (difffpr_cdp_ddpm_table2_col1_manifest.json) except the
# sensing condition. Runs in chunks of CHUNK images (default 20), each as one batch of the batched
# runner (B6F_difffpr_cdp_batched.py: same seeds, about 2x faster; GPU fully used), so it can be
# stopped and resumed:
# chunks whose report.json exists are skipped. Seeds depend only on the image index, so the
# first chunk is identical to the earlier 20-image run, which is reused if present.
#
#   bash rebuttal_baselines/run_difffpr_table2_500.sh
#   python rebuttal_baselines/summarize_difffpr_table2.py      # table when finished
set -u

PYTHON_BIN="${PYTHON_BIN:-python}"
NUM_IMAGES="${NUM_IMAGES:-500}"
CHUNK="${CHUNK:-20}"
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
export PYTHONIOENCODING=utf-8
out_root="runs/rebuttal_baselines/difffpr_cdp_ddpm_table2_500"
reuse_root="runs/rebuttal_baselines/difffpr_cdp_ddpm_table2_missing20"

common=(baselines/B6F_difffpr_cdp_batched.py --split validation --image-size 256 --seed 0 --precision 32
        --device cuda --sampling-mode released_code_ddpm --diffusion-steps 1000
        --inner-raar-steps 1 --raar-beta 0.75 --eps 1e-8 --batch-size "$CHUNK"
        --checkpoint weights/rebuttal/ffhq_10m.pt)
conditions=(
  "c2_ffhq_uniform_L1_25dB|--data-dir data/ffhq256 --mask-design uniform_phase --num-masks 1 --snr-db 25"
  "c3_ffhq_binary_L1_30dB|--data-dir data/ffhq256 --mask-design binary_j --num-masks 1 --snr-db 30"
  "c4_ffhq_gaussian_L1_30dB|--data-dir data/ffhq256 --mask-design gaussian --num-masks 1 --snr-db 30"
  "c5_ffhq_uniform_L2_30dB|--data-dir data/ffhq256 --mask-design uniform_phase --num-masks 2 --snr-db 30"
  "c6_ffhq_uniform_L4_30dB|--data-dir data/ffhq256 --mask-design uniform_phase --num-masks 4 --snr-db 30"
  "c7_bsds500_uniform_L1_30dB|--data-dir data/BSDS500 --mask-design uniform_phase --num-masks 1 --snr-db 30"
)

failed=0
for cond in "${conditions[@]}"; do
  name="${cond%%|*}"
  read -r -a extra <<< "${cond#*|}"
  for ((start = 0; start < NUM_IMAGES; start += CHUNK)); do
    count=$(( NUM_IMAGES - start < CHUNK ? NUM_IMAGES - start : CHUNK ))
    chunk=$(printf "chunk_%05d_%05d" "$start" "$((start + count - 1))")
    save_dir="$out_root/$name/$chunk"
    [[ -f "$save_dir/report.json" ]] && continue
    if [[ "$start" -eq 0 && "$count" -eq 20 && -f "$reuse_root/$name/report.json" ]]; then
      mkdir -p "$save_dir" && cp "$reuse_root/$name/"{report.json,per_sample.csv} "$save_dir/"
      echo "=== [$(date '+%F %T')] reused $name/$chunk from the 20-image run"
      continue
    fi
    echo "=== [$(date '+%F %T')] start $name/$chunk"
    if ! "$PYTHON_BIN" "${common[@]}" "${extra[@]}" --start-index "$start" --max-samples "$count" \
         --save-dir "$save_dir"; then
      echo "=== FAILED $name/$chunk (re-run this script to resume)"
      failed=1
    fi
  done
  echo "=== [$(date '+%F %T')] done $name"
done
echo "=== finished (failed=$failed)"
