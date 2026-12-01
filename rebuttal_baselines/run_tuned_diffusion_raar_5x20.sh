#!/usr/bin/env bash
set -euo pipefail

python rebuttal_baselines/run_tuned_diffusion_raar_5x20.py audit --write-lock
python rebuttal_baselines/run_tuned_diffusion_raar_5x20.py validate --execute
python rebuttal_baselines/run_tuned_diffusion_raar_5x20.py select
python rebuttal_baselines/run_tuned_diffusion_raar_5x20.py test --execute

echo "Completed five-image tuning and paired twenty-image holdout."
