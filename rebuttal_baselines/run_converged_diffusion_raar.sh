#!/usr/bin/env bash
set -euo pipefail

python rebuttal_baselines/run_converged_diffusion_raar.py audit --write-lock
python rebuttal_baselines/run_converged_diffusion_raar.py validate --execute

echo "Completed the fixed-setting 600-iteration validation probe."
echo "Holdout is intentionally blocked pending trajectory audit."
echo "Artifacts: runs/rebuttal_baselines/converged_diffusion_raar/"
