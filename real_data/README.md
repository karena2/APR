# Real-data evaluation: CXIDB-175

Zero-shot evaluation of the frozen APR policy on real optical measurements, kept
separate from the simulated paper experiments (same convention as `ablations/`).

## Data

CXIDB entry 175, Levitan et al., "Single-frame far-field diffractive imaging with
randomized illumination", Opt. Express 2020 (doi:10.1364/OE.397421), CC0.
Place the three files in `real_data/data/CXIDB_ID_175/`:

| File | Content |
|---|---|
| `Optical_Data_ptycho.cxi` | 399-frame ptychography scan, 1000x1000 detector |
| `Optical_Data_ss.cxi` | single shot; identical to scan frame 168 |
| `Optical_Data_ss_defocused.cxi` | defocused single shot (not used yet; needs its own probe) |

Geometry: 532 nm, 5 cm, 5.2 um detector pixels, 5.1 um object-plane pixels.
The sample is a chrome-on-glass Siemens star (amplitude object); the probe is a
circular aperture with a pixel-scale random phase (randomized zone plate).

## Object model and scoring (current; read first)

**Object model.** The star's information is in the magnitude (chrome about 7% of glass); its
phase is flat on glass (0.06 rad in the reference) and undefined on chrome. It is therefore a
real non-negative object up to the global phase: the phase is known and the magnitude is unknown,
the counterpart of the paper's phase-only objects (known modulus, unknown phase). Every method --
all baselines and every action of the agent's library, including Unrolled RAF's internal
projection and the initializer -- uses the same constraint set
(`real_data_object_model.install(..., constraint=...)`, flag `--object-model`):

* `real_nonneg` (default): x = e^{i phi} a, 0 <= a <= 1 on the probe support, phi = global phase;
* `passive` (earlier runs): |x| <= 1 on the support, phase free. Two unknowns per pixel: the
  reconstructions fit the measured frame 2-3x better than the true object
  (`real_data_theory_checks.py`), i.e. the free phase absorbs noise and model errors, and the
  chrome comes out about 3.5x too bright.

Synthetic training targets have a flat phase (`real_data_synthetic_targets.make_target`).
The cdtools RPI baseline runs cdtools' own model, without any object constraint.

**Scoring v2** (`real_data_common.register_and_score`, used by every script):

* **Alignment.** The reference patch of a held-out frame is cut at its *nominal* scan position:
  the 10 test frames were excluded from the ptychographic calibration, so their positions were never
  refined (refined calibration frames moved by 7.8 um on average, i.e. 0.5-1.5 pixels of the
  500 x 500 object grid). Each estimate is shifted by the sub-pixel shift that minimizes the
  magnitude error (Nelder-Mead from the cross-correlation estimate). The earlier registration
  underestimated this shift and was not idempotent, so earlier PSNRs were 0.5-1.4 dB too low.
* **Magnitude PSNR / SSIM**: |estimate| with a real least-squares scale, inside the eroded probe
  support. The earlier "amplitude" metrics used a complex scale, which let phase errors lower
  the magnitude score.
* **Phase RMS on glass**: wrapped phase difference on bare glass after removing the global phase
  (the reference phase is defined only where light passes). Read it together with the
  magnitude: a featureless output also has a flat phase.
* **Chrome/glass ratio** (reference about 0.07) and **complex NRMSE** (complex least-squares scale).

`real_data_rescore.py` re-scores every saved run (writes `scores_v2.json`; old `summary.json`
files are kept), and `real_data_report.py` writes the table `runs/real_data_summary.md` (without
the leaky fine-tuning runs and the superseded subtract-background runs). `run_object_model_step1.sh`
re-tests the trained agent and re-runs the baselines with the real non-negative model, then
re-scores and reports. Data-similarity checks: `real_data_similarity.py`; separate-metric
diagnostics: `real_data_metrics_separate.py`. Result figures (`real_data_figure.py`, written to
`runs/figures/`): `magnitude.png` (reconstructions and a zoom on the finest spokes), `phase.png`
(phase on glass, free vs known phase) and `training.png` (retraining curve and template choice).

The sections below describe the earlier pipeline (passive object model, old scoring); their
numbers are superseded by `runs/real_data_summary.md`.

## One command

`python real_data/code/real_data_pipeline.py` runs every step below in order
(calibration, cdtools RPI, fixed baselines, frozen policy, fine-tuning, evaluation,
report), skips steps whose results exist, and writes the table
`runs/real_data_summary.md` and the figure `runs/real_data_comparison.png`. Use
`--steps finetune evaluate report` to run only part of it, `--epochs N` to change the
fine-tuning length, and `--force` to recompute.

## Pipeline (run from the repository root, `torch-env` with `cdtools-py`)

1. `python real_data/code/real_data_calibrate.py`
   Ptychographic reconstruction (cdtools FancyPtycho, 300 Adam epochs, ~6 min on an
   RTX 3090) on 389 frames. Frame 168 and 9 random frames (seed 0) are held out
   and never enter the reference. Output: `runs/real_data_calibration/`.
2. `python real_data/code/real_data_rpi_cdtools.py`
   Levitan et al.'s randomized probe imaging (cdtools RPI, 1000 Adam iterations,
   lr 0.02, object grid 500x500) on the held-out frames.
3. `python real_data/code/real_data_eval_agent.py [options]`
   Frozen PPO controller `real_data/checkpoints/B12_controller.pt`
   with the paper's evaluation settings (stochastic actions, 600 iterations,
   same library and learned operators). No retraining or fine-tuning.

## What is changed for real data (and what is not)

Unchanged: controller weights, library, learned Unrolled RAF and DRUNet weights,
evaluation settings. Changed only at runtime, inside `real_data/code/`:

* **Forward model** (`real_data_operator.py`): `A x = F(P * U x)` with the calibrated
  probe `P` and Fourier upsampling `U` from a 500x500 object grid, the RPI model.
  Validated on training frames: predicted vs measured intensities correlate at 0.97.
* **Object model** (`real_data_object_model.py`): the unit-modulus projection is replaced
  by a passive-object projection `support * x * min(1, a_max/|x|)`, and the prior
  representation denoises `|x|` instead of the phase.
* **Scalars** calibrated on training frames only: intensity scale and bare-glass
  transmission. The operator is normalized so that `mean(A^H A)` = 1 on the support.
* **Initializer**: the library truncated spectral method on the object grid, or a
  uniform object on the probe support (`--init uniform`, the RPI default).

Diagnostic options: `--units {intensity,glass}`, `--fixed-action '{...}'` (run one
library action instead of the policy), `--allowed-solvers ...` (mask the policy's
solver head without changing its weights).

## Known mismatches with the training regime

* The real operator is far from an isometry (`A^H A 1` spans 0.1-2.3 on the
  support), so projection templates (RAAR, ADMM) that assume `A^H A = I` diverge.
* The object is an amplitude object, while policy and learned operators were
  trained on phase-only faces.
* The spectral initializer is poor for this probe (about 4.9 dB), unlike in simulation.

## Results (10 held-out frames, mean ± std) -- superseded

Passive object model and the old scoring; see `runs/real_data_summary.md` for the current table.
All methods use the same calibrated operator and scoring; APR and amplitude flow start
from a uniform object on the probe support, in bare-glass units (`--units glass`).

| Method | Complex NRMSE | Amplitude PSNR (dB) | Amplitude SSIM | Time (s) |
|---|---|---|---|---|
| RPI (Levitan et al.) | 0.313 ± 0.028 | 16.11 ± 0.54 | 0.416 ± 0.116 | 15.8 |
| Amplitude flow, fixed (step 1, 600 it.) | 0.360 ± 0.030 | 15.29 ± 0.71 | 0.399 ± 0.106 | 9.0 |
| Frozen APR, full library | 0.765 ± 0.081 | 7.69 ± 0.90 | 0.095 ± 0.042 | 32.8 |
| Frozen APR, solver head masked to gradient templates | 0.357 ± 0.046 | 15.08 ± 1.01 | 0.415 ± 0.082 | 32.3 |

Paired over the 10 frames, the masked frozen APR is 1.02 ± 0.52 dB below RPI in PSNR
(better on 1/10) with equal SSIM (better on 5/10), and matches fixed amplitude flow
(-0.20 ± 0.34 dB). It selects Unrolled RAF in 97% of steps. The full library fails
because the policy occasionally selects RAAR/ADMM, which diverge on this non-isometric
operator. With the spectral initializer every configuration fails (about 5 dB).
Conclusion: without adaptation, the frozen policy does not transfer to this real
amplitude-object setting; it at best matches a single fixed gradient template.
Regenerate the table and figure with `python real_data/code/real_data_report.py`.

## Forward model: ours vs cdtools RPI

| | cdtools RPI | Ours (`--background-model additive`, default) |
|---|---|---|
| Exit wave | probe x Fourier-upsampled object (`RPI_interaction`) | identical (same padding, x2 scale) |
| Propagation | `far_field` (centered unitary FFT) | identical (`fft2c`) |
| Background | additive, `I = abs(F)^2 + b` | additive, in the fidelity (`real_data_background_fidelity.py`) |
| Data term | unweighted amplitude MSE | same for "amplitude"; Huber on the same residual for "robust" |
| Per-frame probe weight | not used by RPI (object absorbs it) | global scale from training frames |
| Object constraint | none | passive amplitude bound and probe support |

The earlier results (`real_data_*` without `bg_`) used `--background-model subtract`
(subtract the background and clip at zero). The background is about 40% of the detected
signal, and subtracting it biased dim pixels: with the additive model, fixed amplitude flow
improves from 15.01 to 16.73 dB on frames 6, 69, 168, 250 (1000 iterations).

Equivalence check (same four frames, 1000 iterations, uniform init): the `rpi_adam` action
without amplitude bound gives 15.77 dB, cdtools RPI 15.87 dB, so the RPI action reproduces
the published method. With the passive bound it gives 16.50 dB.

## Training from scratch with the paper's formulation (`real_data_train_agent.py`)

Follows the paper exactly (decision every iteration; 14-statistic state; auxiliary reset
of Eq. 7; categorical + Beta policy; PPO + GAE with the B12 hyperparameters and control
ranges; reward of Eq. 11 with PSNR computed through V as in Section 4). Data-specific
choices allowed by the formulation:

* library built from the baselines that work on this physics: templates amplitude flow,
  RPI iteration (Adam, = cdtools RPI), Unrolled RAF (rebuttal B8A); fidelity:
  background-aware amplitude; priors: none, TV, DRUNet;
* training objects: synthetic glass/chrome targets (`real_data_synthetic_targets.py`: stars with random
  spoke counts and sizes, bar targets, letters, shapes; flat phase), measured with the real
  probe, background, and noise model; `--ffhq-fraction` mixes in face-based objects;
* the Siemens star is never used for training: 10 calibration frames for validation, the
  10 held-out frames only for the final test.

```powershell
python real_data/code/real_data_train_agent.py
python real_data/code/real_data_eval_agent.py --checkpoint real_data/runs/real_data_train_scratch/controller_best.pt --out-dir real_data/runs/real_data_trained_scratch_realnonneg
```

(`--object-model real_nonneg` is the default for training and testing.) Target to beat: the best baseline
with the same object model in `runs/real_data_summary.md`.

Note: the earlier fine-tuning runs used real calibration frames of the same specimen as
training data, which overlap the test frames; their results should not be reported.

## Fine-tuning the agent

`python real_data/code/real_data_finetune_agent.py [options]` fine-tunes the B12
controller with PPO for this setting and writes `controller_best.pt` (selected on
validation frames), `controller_latest.pt`, per-epoch checkpoints, and `history.json/csv`
to `--out-dir` (default `real_data/runs/real_data_finetune`). Then evaluate on the
held-out frames:

```powershell
python real_data/code/real_data_eval_agent.py --units glass --init uniform --checkpoint real_data/runs/real_data_finetune/controller_best.pt --out-dir real_data/runs/real_data_finetuned_apr
```

* **Data** (`--source mixed` by default): real calibration-split frames with the
  ptychographic reference as ground truth, and simulated amplitude objects from FFHQ
  train images (binary chrome-like or graded transmission, weak phase) measured with the
  calibrated operator and the fitted noise model. 10 calibration frames are kept for
  validation; the 10 held-out test frames are never used.
* **Reward**: amplitude PSNR inside the probe support after a complex scalar alignment
  (`real_data_object_model.install_amplitude_reward`), instead of the wrapped-phase PSNR.
* **PPO**: exact B12 settings (lr 3e-5, 24-step rollouts, batch-shared actions), batch 8,
  10 epochs by default. `real_data_setup.make_logprob_consistent` fixes a mismatch in the
  core controller: `_evaluate_actions` clamps Beta units to `[1e-4, 1 - 1e-4]` but
  `select_action` scores the unclamped sample, which made the approximate KL reach
  10-30 on real data, so every PPO update stopped after one minibatch. With the fix,
  the initial KL is about 1e-4. The core code is unchanged.
* **Library options**: `--add-rpi-template` appends the RPI iteration (one Adam step on
  the amplitude loss, `real_data_rpi_template.py`) and initializes its head row from amplitude
  flow; `--allowed-solvers` masks the solver head during training and validation.

Single-template checks on frames 6, 69, 168, 250 (600 iterations, uniform init, mean
amplitude PSNR): amplitude flow 15.01 dB, RPI-Adam template 14.58 dB, cdtools RPI
15.88 dB. The remaining gap to cdtools RPI is not the optimizer; it most likely comes
from the background model (we subtract the calibrated background and clip at zero,
cdtools keeps it additive in the forward model), which would require a
background-aware fidelity in the library.

## Metrics

Scoring v2, described at the top ("Object model and scoring"): alignment to the unrefined
reference position, magnitude PSNR/SSIM with a real scale, phase RMS on bare glass, chrome/glass
ratio and complex NRMSE, all inside the eroded probe support (the corners of the bounding box
carry no data and are excluded). The reference phase is meaningless where the chrome blocks the
light, so the phase is scored on glass only, and the magnitude metrics are the primary ones.
