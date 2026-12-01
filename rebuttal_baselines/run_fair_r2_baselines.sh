#!/usr/bin/env bash
set -euo pipefail

echo "This workflow now stops after the fixed-setting 600-iteration validation probes."
echo "The holdout must not run until the trajectories have been audited."
bash rebuttal_baselines/probe_r2_600.sh
