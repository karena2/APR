#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PROJECT_DIR="$(cd -- "${BASELINE_DIR}/../.." && pwd)"

DATA_DIR="${1:-${PROJECT_DIR}/data/ffhq256}"
CHECKPOINT="${2:-${PROJECT_DIR}/pretrained_weights/ffhq_10m.pt}"
OUTPUT_DIR="${3:-${PROJECT_DIR}/runs/difffpr_cdp_ddpm_table2_column1}"

PYTHONPATH="${BASELINE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}" \
python -m difffpr_cdp run \
  --data-dir "${DATA_DIR}" \
  --checkpoint "${CHECKPOINT}" \
  --output-dir "${OUTPUT_DIR}" \
  --device cuda
