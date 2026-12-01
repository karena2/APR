#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
exec "$PYTHON_BIN" rebuttal_baselines/run_difffpr_cdp_20x3.py "$@"
