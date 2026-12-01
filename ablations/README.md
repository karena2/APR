# Agent ablations

This folder keeps all agent-ablation code and outputs separate from the original
paper experiments.

## Fixed experimental protocol

- Dataset: FFHQ-256
- Training split: `train`, 10,000 images
- Validation/evaluation split: `validation`, first 500 images
- Image size: 256
- Mask: uniform phase
- Snapshots: L=1
- Measurement noise: SNR 30 dB
- Training: 10 complete epochs, batch size 128, 24-step PPO rollouts
- Main evaluation: 600 reconstruction iterations
- Evaluation actions: stochastic, matching the reported B12 runs
- Seed: 0

Training is not a smoke test: every learned ablation uses all 10,000 configured
training images for every epoch. The main evaluation uses all 500 configured
validation images.

## Folder structure

```text
ablations/
  code/
    run_agent_ablation_suite.py
  runs/
  README.md
```

Each learned experiment saves all epoch checkpoints, `controller_latest.pt`,
`controller_best.pt`, the final `controller.pt`, per-epoch timing and memory,
and a complete 500-image evaluation.

## Run all ablations

From the repository root, activate the Python environment that contains PyTorch,
then run:

```powershell
python ablations/code/run_agent_ablation_suite.py --skip-existing
```

Run the additional inference-iteration study with:

```powershell
python ablations/code/run_agent_ablation_suite.py --skip-existing --include-iteration-budget
```

Run the near-field generalization evaluation with:

```powershell
python ablations/code/run_agent_ablation_suite.py --skip-existing --include-near-field
```

To run only A0 on the near-field model, without training or running any other
ablation:

```powershell
python ablations/code/run_agent_ablation_suite.py --skip-existing --near-field-only
```

The near-field evaluation uses a coded Fresnel transfer-function operator with
the original B12 controller, 50 FFHQ validation images, evaluation batches of
10, L=1, 30 dB, and 600
iterations. Defaults are 670 nm wavelength, 6.5 micrometre pixel pitch, and
one propagation distance of 160 mm (16 cm). The near-field operator follows
Jerez et al.'s angular-spectrum model, A = F^-1 T F, with the exact Helmholtz
square-root transfer function. Override the optical sampling with
`--near-field-wavelength-nm` and `--near-field-pixel-pitch-um`. Override the
near-field sample count with `--near-field-samples`. Override its batch size
with `--near-field-batch-size`.

## All baselines on one near-field configuration

To evaluate every method currently registered by `Baseline_final.py` on one
near-field configuration:

```powershell
python ablations/code/run_all_near_field_baselines.py --skip-existing
```

This uses 50 FFHQ validation images, batch size 10 where the baseline supports
batched evaluation, one uniform-phase snapshot, 30 dB noise, 600 iterations,
670 nm wavelength, 6.5 micrometre pixel pitch, and one 160 mm propagation
distance. Existing learned weights are evaluated without retraining. Outputs
are saved under `ablations/runs/near_field_paper_670nm_z160mm`.

Use `--dry-run` to print every command without starting work.

## Moving between computers

Copy the complete `ablations` folder into the root of the same
`Agentic-Nonlinear` repository on the second computer. The launcher contains
`agent_support.patch` and automatically installs the required controller and
runner additions if they are missing. You therefore do not need to copy those
modified files separately.

The base repository must still contain its normal `Agent/`, `blocks/`, `config/`,
`utils/`, dataset, pretrained weights, and learned B8A checkpoint. Ablation
checkpoints and results remain inside `ablations/runs`, so copying this folder
transfers all completed and partially completed ablation work.

## PPO log-probability mismatch diagnosis

`python ablations/code/diagnose_ppo_logprob.py --epochs 1 2 3 5 10 15 20 25 30 --inference`
replays B12 training rollouts (exact B12 arguments, batch 128, 24 steps, 4 rollouts per
checkpoint) and measures the mismatch between the log-probability stored at sampling
(`select_action`, unclamped Beta unit) and the one recomputed by `update_policy`
(`_evaluate_actions`, unit clamped to `[1e-4, 1 - 1e-4]`). Results:
`runs/ppo_logprob_diagnosis.json` and `.log`.

| Checkpoint | First-minibatch KL (mean / max) | PPO early stop | Steps affected |
|---|---|---|---|
| epoch 1 | 0.0036 / 0.014 | 0 % | 1.0 % |
| epoch 2 | 0.0021 / 0.0086 | 0 % | 1.0 % |
| epoch 3 | 0.0013 / 0.0051 | 0 % | 2.1 % |
| epoch 5 | 0.0047 / 0.013 | 0 % | 4.2 % |
| epoch 10 | 0.19 / 0.47 | 75 % | 8.3 % |
| epoch 15 | 0.39 / 0.72 | 75 % | 9.4 % |
| epoch 20 | 0.76 / 1.25 | 100 % | 15.6 % |
| epoch 25 | 1.21 / 1.74 | 100 % | 20.8 % |
| epoch 30 (final) | 1.26 / 1.87 | 100 % | 21.9 % |

The mismatch comes from the prior-strength head only (the RAAR head adds a few samples at epochs 3-5).
Its Beta became U-shaped (median alpha 0.63 -> 0.21), so samples below 1e-4 become
frequent and the clamped log-density is lower (log-ratio down to -30, ratio -> 0; never above 1.2).
Those steps contribute no policy gradient; from epoch ~10 the KL early stop limits each PPO
update to one minibatch step. Inference (L = 1, 600 iterations) samples the prior-strength
unit below 1e-4 in 23 % of steps, but clamping would change the physical controls by at most
2e-6 (prior strength, range [0, 0.02]) and 0.003 (ADMM penalty, 0.06 %), so reported
evaluations are unaffected. Validation PSNR had plateaued at epoch 2, before the mismatch grew.

## Trained ablation agents (merged from Emmanuel's machine, 2026-10-02)

| Folder | Training | Evaluation | Used in the paper |
|---|---|---|---|
| `karen/L4_train_L1_eval/A0..A6/training/controller.pt` | L = 4, 10 epochs | - | the agents of Tables 4 and 5 |
| `karen/L4_train_L1_eval/*/evaluation_600` | | 20 images, uniform phase, L = 1 | Table 5 (`A0E_*` forced components, reference A0 = 37.527 dB) |
| `karen/L4_train_L1_eval_binary_j/*/evaluation_600` | | 20 images, **binary {±j}** masks, L = 1 | **Table 4 values** (A0 37.513 ... A8 24.059), although the caption says uniform phase |
| `karen/A0..A7` | L = 1, 10 epochs | 100 images, uniform phase | not used (L = 1 training fails: A0 31.9 dB) |

The uniform-phase evaluations of the same agents (A0 37.53, A1 37.99, A2 37.94, A3 37.96, A4 37.86,
A5 32.46, A6 30.31, A7 31.67, A8 24.06) agree with the binary-mask values to within 0.15 dB. A0† (30-epoch
B12 policy) has only a binary-mask 20-image evaluation (`A0B_full_agent_30epoch`, 37.689 dB).
These agents were trained with Emmanuel's B8A checkpoint; see `emmanuel_conflicts/README.md`.
