#!/usr/bin/env bash
set -euo pipefail

echo "[R2 probe 1/2] Diffusion-regularized RAAR: fixed setting, 600 iterations"
python rebuttal_baselines/run_converged_diffusion_raar.py audit --write-lock
python rebuttal_baselines/run_converged_diffusion_raar.py validate --execute

echo "[R2 probe 2/2] Online-RED-style pair: fixed selected setting, 600 iterations"
python rebuttal_baselines/run_converged_red.py audit --write-lock
python rebuttal_baselines/run_converged_red.py validate --execute

echo "Validation probes complete. Do not run the holdout yet."
echo "Ask Codex to audit the 500-to-600 iteration trajectories."
