#!/usr/bin/env bash
# Experiments C, D, E (first agent = B12, the paper's policy; second agent = the policy trained on
# synthetic targets measured with the real probe, background and noise).
#
# The reward check (real_data_reward_check.py) showed that the paper's reward PSNR keeps rising while the
# magnitude quality (scored with a fitted scale on the eroded support, as for every method) falls. From v3
# epoch 2 to 10: +3.1 dB reward, -1.0 dB evaluation. Two causes: the reward fixes the brightness to
# glass = 1 (~0.8 dB of the gap), and it is computed on the whole projection support, whose weakly lit rim
# (52% of the pixels) carries ~78% of the error (the rest). With a fitted scale on the evaluation region
# the reward tracks the evaluation (-1.04 vs -1.04 dB). C, D, E therefore use the same reward (Eq. 11,
# gamma 0.95, terminal 0.1) with the PSNR computed through V_s(x) = min_c ||c x - x*||^2 (complex scale c
# instead of a unit-modulus factor) on the evaluation region. A first C run with the scale only (whole
# support) was stopped after 2 epochs: runs/real_data_train_v4_scaled_fullsupport_partial.
#
#   C: second agent v4 = v3 (100-iteration rollouts, batch 64, 10 x 2048) with the scale-invariant reward;
#      checkpoint chosen on synthetic targets only (no frame of the scan).
#   D: first agent fine-tuned on the same synthetic data and reward; library = second agent's templates
#      (amplitude flow, Unrolled RAF = B12's own model, RPI from the amplitude-flow row); RAAR/ADMM removed;
#      value head refitted before the first update; 6 epochs; selection on synthetic targets.
#   E: UPPER BOUND. The better of C and v2 (on synthetic validation) fine-tuned with half of the batches made
#      of real calibration frames (target: magnitude of the ptychographic reference); every frame overlaps
#      the test frames on the specimen; 5 epochs; selection on real calibration frames.
# Each model is then tested on the 10 held-out frames at 600, 300 and 100 iterations.
#   bash real_data/run_agents_CDE.sh        (from the repository root)
set -u
PY="${PYTHON_BIN:-python}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONIOENCODING=utf-8
R=real_data/runs
COMMON=(--reward complex_scaled --reward-region scored --horizon 100 --batch-size 64 --samples-per-epoch 2048)

test_model() {  # checkpoint, output folder
  for k in 600 300 100; do
    out="$2"; [ "$k" = 600 ] || out="$2_K$k"
    "$PY" real_data/code/real_data_eval_agent.py --checkpoint "$1" --iterations "$k" --out-dir "$out"
  done
  "$PY" real_data/code/real_data_rescore.py
  "$PY" real_data/code/real_data_report.py > /dev/null
}

echo "=== [$(date '+%F %T')] C: second agent v4 (scale-invariant reward)"
"$PY" real_data/code/real_data_train_agent.py "${COMMON[@]}" --epochs 10 --select-on synthetic \
  --out-dir $R/real_data_train_v4_scaled
test_model $R/real_data_train_v4_scaled/controller_best.pt $R/real_data_trained_v4_scaled

echo "=== [$(date '+%F %T')] D: first agent fine-tuned on synthetic targets"
"$PY" real_data/code/real_data_train_agent.py "${COMMON[@]}" --epochs 6 --select-on synthetic \
  --init-checkpoint real_data/checkpoints/B12_controller.pt --solvers amplitude_flow unrolled_raf rpi_adam \
  --critic-warmup-batches 8 --out-dir $R/real_data_train_first_agent_ft
test_model $R/real_data_train_first_agent_ft/controller_best.pt $R/real_data_first_agent_ft

echo "=== [$(date '+%F %T')] E: upper bound, fine-tuning on real calibration frames"
INIT=$("$PY" -c "
import json, pathlib
c = json.loads(pathlib.Path('$R/real_data_train_v4_scaled/history.json').read_text())
c_best = max(r['val_synth_magnitude_psnr_db'] for r in c)
sel = pathlib.Path('$R/real_data_train_v2/selection_synthetic.json')
v2 = json.loads(sel.read_text()) if sel.exists() else None
v2_best = max(r['val_synth_magnitude_psnr_db'] for r in v2['rows']) if v2 else -1e9
if v2_best > c_best:
    print(f\"$R/real_data_train_v2/controller_epoch_{v2['best_epoch_synthetic']:03d}.pt\")
else:
    print('$R/real_data_train_v4_scaled/controller_best.pt')
")
echo "E starts from $INIT"
"$PY" real_data/code/real_data_train_agent.py "${COMMON[@]}" --epochs 5 --select-on real --real-fraction 0.5 \
  --init-checkpoint "$INIT" --critic-warmup-batches 8 --out-dir $R/real_data_train_second_agent_realft
test_model $R/real_data_train_second_agent_realft/controller_best.pt $R/real_data_second_agent_realft
echo "=== [$(date '+%F %T')] finished"
