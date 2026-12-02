# Ablations, controls and the near-field model

Everything is run from the repository root. Outputs go to `ablations/runs/`.

## Protocol

* FFHQ-256, uniform-phase masks, 30 dB, truncated spectral initialization, seed 0.
* Training of the retrained controllers: `L = 4` snapshots, 10,000 images, batch 128, rollouts of 24 iterations,
  10 epochs (the main policy uses the same procedure for 30 epochs).
* Evaluation: `L = 1` snapshot, the first 20 images of `data/ffhq256/validation`, 600 iterations, sampled actions
  with a seeded stream, one image per batch.
* Every experiment starts from the training settings of the APR policy (`B12_DEFAULT_ARGS` of
  `baselines/B12_agentic_selector.py`: action ranges, PPO hyperparameters, library) and changes only what the
  table below says.

## Experiments

`ablations/code/run_agent_ablation_suite.py` trains and evaluates:

| Experiment | Table of the paper | What changes |
|---|---|---|
| `A0_full_B12_reference` | A0-dagger | The main policy (30 epochs), evaluated on the same 20 images. |
| `A0_full_agent_retrained` | A0 | Full agent retrained for 10 epochs: the reference of A1-A6. |
| `A1_fixed_solver_unrolled_raf` | A1 | Solver fixed to Unrolled RAF. |
| `A2_fixed_likelihood_amplitude` | A2 | Fidelity fixed to amplitude. |
| `A3_fixed_prior_drunet` | A3 | Prior fixed to DRUNet. |
| `A4_fixed_hyperparameters` | A4 | Continuous controls fixed (step 0.01, ADMM penalty 3.5, RAAR relaxation 0.55, prior strength 0). |
| `A5_nonlearned_library_only` | A5 | No learned components: classical solvers, priors none and TV. |
| `A6_hyperparameters_only` | A6 | Discrete action fixed (Unrolled RAF, amplitude, DRUNet); only the controls are learned, and the Unrolled RAF update takes the step chosen by the agent (`--learned-action-use-agent-step`) instead of its learned layer step. |
| `A7_random_library` | A7 | Solver, fidelity and prior drawn uniformly at random, fixed controls; no training. |
| `A0E_solver_*`, `A0E_likelihood_*`, `A0E_prior_*` | Library restriction without retraining | One component of the frozen A0 policy is forced at every iteration (`--force-solver`, `--force-likelihood`, `--force-prior` of `Agent/runner.py`). |

```bash
# evaluate everything with the released controllers (no training)
python ablations/code/run_agent_ablation_suite.py --weights-root ablations/weights --skip-existing

# train A0-A6 (10 epochs each) and evaluate everything
python ablations/code/run_agent_ablation_suite.py --skip-existing

# a subset, or only the commands
python ablations/code/run_agent_ablation_suite.py --experiments A0_full_agent_retrained A0E_prior_tv --dry-run
```

The released controllers A0-A6 were trained with a second training run of Unrolled RAF (same settings as the one
of the main experiments), released as `ablations/weights/B8A_unrolled_raf/checkpoint.pt`. With `--weights-root`,
the suite uses it as the learned update for every experiment except the main policy, which keeps its own; with
it, the evaluations reproduce the values of the paper for every image. `--learned-action-checkpoint` overrides
the choice.

Each experiment writes `ablations/runs/<experiment>/evaluation_600/report.json` (summary and per-image rows),
`per_sample.csv` and `action_trace.csv`. Options `--train-num-masks`, `--eval-num-masks`, `--train-mask-design`
and `--eval-mask-design` change the protocol.

The forced-component option is a reimplementation: the policy's choice is drawn as usual and then replaced, so the
random stream of the remaining decisions is that of the unforced policy. The one-step greedy selector of the paper
(A8) is not part of this release.

## Near-field sensing model

`ablations/code/near_field_operator.py` replaces the far-field operator by the angular-spectrum model
`A = F^-1 T F` with the transfer function `T = exp(-j k0 z sqrt(1 - (kx/k0)^2 - (ky/k0)^2))`; the policy and
every learned component stay frozen, and each method is given the matched forward and adjoint operators.

```bash
# every method of the main comparison, 50 FFHQ images, 670 nm, 6.5 um pixels, z = 160 mm, L = 1, 30 dB
python ablations/code/run_all_near_field_baselines.py --skip-existing

# only the main APR policy
python ablations/code/run_agent_ablation_suite.py --near-field-only
```

`--wavelength-nm`, `--pixel-pitch-um` and `--distance-mm` change the optics; `--dry-run` prints the command.
