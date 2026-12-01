#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" rebuttal_baselines/run_difffpr_cdp_ddpm_table2_col1.py audit --write-lock
"$PYTHON_BIN" rebuttal_baselines/run_difffpr_cdp_ddpm_table2_col1.py run \
  --python "$PYTHON_BIN" \
  --execute
"$PYTHON_BIN" rebuttal_baselines/run_difffpr_cdp_ddpm_table2_col1.py aggregate
