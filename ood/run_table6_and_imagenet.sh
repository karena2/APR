#!/usr/bin/env bash
# Table 6 APR (B) dashes, then the new ImageNet conditions with APR (T) and APR (B).
# Runs one job after another on the GPU; every job resumes from its last finished
# 10-image chunk, so re-running this script only redoes what is missing.
#
#   bash ood/run_table6_and_imagenet.sh
#
# Log: runs/ood/logs/table6_and_imagenet.log (one status line per job at the end).
set -u

PYTHON_BIN="${PYTHON_BIN:-python}"
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
export PYTHONPATH="$project_root/ood/reporting_compat${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONIOENCODING=utf-8

common=(ood/run_ood.py --ffhq-dir data/ffhq256 --imagenet-dir data/ood_imagenet100 --num-images 20 --chunk-size 10)
jobs=(
  "table6_bregman|--init bregman_spectral"
  "imagenet_res_T|--datasets imagenet --resolutions 128 512"
  "imagenet_res_B|--datasets imagenet --resolutions 128 512 --init bregman_spectral"
  "imagenet_snr25_T|--datasets imagenet --snr-db 25"
  "imagenet_snr25_B|--datasets imagenet --snr-db 25 --init bregman_spectral"
  "imagenet_snr20_T|--datasets imagenet --snr-db 20"
  "imagenet_snr20_B|--datasets imagenet --snr-db 20 --init bregman_spectral"
  "imagenet_L2_T|--datasets imagenet --num-masks 2"
  "imagenet_L2_B|--datasets imagenet --num-masks 2 --init bregman_spectral"
  "imagenet_L4_T|--datasets imagenet --num-masks 4"
  "imagenet_L4_B|--datasets imagenet --num-masks 4 --init bregman_spectral"
)

status=()
for job in "${jobs[@]}"; do
  name="${job%%|*}"
  read -r -a extra <<< "${job#*|}"
  echo "=== [$(date '+%F %T')] start $name: ${extra[*]}"
  if "$PYTHON_BIN" "${common[@]}" "${extra[@]}"; then
    status+=("$name: ok")
  else
    status+=("$name: FAILED (re-run this script to resume)")
  fi
  echo "=== [$(date '+%F %T')] end $name"
done

echo "=== summary"
printf '%s\n' "${status[@]}"
