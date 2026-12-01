#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 2 ]]; then
  echo "Usage: bash ood/run_3090_minimal.sh [IMAGENET_VAL_DIR] [IMAGENET_GROUND_TRUTH]"
  exit 2
fi

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
imagenet_source=""
if [[ $# -ge 1 ]]; then
  imagenet_source="$(realpath "$1")"
fi
imagenet_ground_truth="${2:-}"
imagenet_subset="$project_root/data/ood_imagenet100"
ffhq_dir="$project_root/data/ffhq256"
output_dir="$project_root/runs/ood/b12/minimal"
reporting_compat_dir="$project_root/ood/reporting_compat"

cd "$project_root"

if [[ -n "${PYTHONPATH:-}" ]]; then
  export PYTHONPATH="$reporting_compat_dir:$PYTHONPATH"
else
  export PYTHONPATH="$reporting_compat_dir"
fi

if [[ ! -d "$ffhq_dir/validation" ]]; then
  echo "FFHQ validation split not found: $ffhq_dir/validation" >&2
  exit 1
fi

if [[ ! -f "$imagenet_subset/subset_manifest.json" ]]; then
  if [[ -z "$imagenet_source" || ! -d "$imagenet_source" ]]; then
    echo "No prepared subset or valid ImageNet validation directory was found." >&2
    exit 1
  fi
  prepare_command=(
    python ood/prepare_imagenet_subset.py
    --source "$imagenet_source"
    --output "$imagenet_subset"
    --num-images 100
  )
  if [[ -n "$imagenet_ground_truth" ]]; then
    prepare_command+=(--ground-truth "$(realpath "$imagenet_ground_truth")")
  fi
  "${prepare_command[@]}"
else
  echo "Using existing auditable ImageNet subset: $imagenet_subset"
fi

common_arguments=(
  --ffhq-dir "$ffhq_dir"
  --imagenet-dir "$imagenet_subset"
  --output "$output_dir"
  --protocol minimal
  --num-images 100
  --chunk-size 10
  --action-seed-base 202604
  --gpu 0
)

echo "Validating the complete command matrix without using the GPU..."
python ood/run_ood.py "${common_arguments[@]}" --dry-run

echo "Starting the serious 400-reconstruction OOD evaluation..."
python ood/run_ood.py "${common_arguments[@]}"
