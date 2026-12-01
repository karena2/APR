# Agent Phase Retrieval (APR)

Code of the paper *Agent Phase Retrieval: Adaptive Optimization via Reinforcement Learning*.

Phase retrieval is solved here as a modular pipeline, `initializer -> solver -> fidelity -> prior`, on the
coded-diffraction model `y = |A x|^2`. APR trains a reinforcement-learning agent that chooses, at every iteration,
the solver, the fidelity term, the prior and their continuous parameters from a library of operators.

## Repository map

| Path | Content |
|---|---|
| `core/`, `config/`, `utils/` | Forward operator (`core/operator_cdp.py`), reconstruction state, component registry, configuration, data loading and metrics. |
| `blocks/` | The library of operators: initializers (`init/`), solvers (`solvers/`), fidelity terms (`likelihoods/`), priors (`priors/`), and complete reconstructors (`reconstructors/`, the DiffFPR-CDP adaptation). |
| `Agent/` | The agent: policy and PPO update (`controller.py`), the reconstruction loop that applies the selected operators (`switcher.py`), training and evaluation (`runner.py`). See `Agent/README.md`. |
| `baselines/` | One script per method of the comparison (B0 to B14). In the A/B pairs, B replaces the initializer by the Bregman spectral one. `B12_agentic_selector.py` trains and evaluates APR. `Baseline_final.py`, at the root, runs the suite. |
| `rebuttal_baselines/` | Frozen protocols of the baseline comparison: manifests, locks with the hashes of sources and checkpoints, runners and post-processing. See its README. |
| `ablations/` | Ablations of the agent and the near-field sensing model. See its README. |
| `ood/` | Evaluation of the frozen policy under distribution shift (ImageNet content, grid size). See its README. |
| `real_data/` | Evaluation on real optical measurements (CXIDB entry 175): calibration, object model, baselines, training of the agent and figures. See its README. |
| `theory/` | Numerical illustration of the theory section (toy contraction experiment) and the one-step regret of the trained agent. See its README. |
| `tests/` | Unit tests: `python -m unittest discover -s tests` from the repository root. |
| `src/difffpr_cdp/`, `scripts/` | Self-contained release of the DiffFPR-CDP baseline, described in the last section of this file. |
| `docs/`, `papers/` | Mathematical notes on the framework (in Spanish) and the papers of the baselines. |
| `demos/`, `sweeps/`, `tools/` | Demos of each block, hyperparameter sweeps, dataset preparation and profiling. |

The experiment folders (`ablations/`, `ood/`, `real_data/`, `rebuttal_baselines/`, `theory/`) are run from the
repository root and keep their own code, apart from the code of the main experiments.

Not in this branch yet: three launchers (`rebuttal_baselines/train_one_unrolled_checkpoint.sh`,
`rebuttal_baselines/run_r3_apr.sh`, `ablations/run_r3_open_loop_20.sh`) and `tests/test_baseline_logic.py` use
options and functions of a second version of `Agent/runner.py`, `baselines/unrolled_common.py` and
`ablations/code/run_agent_ablation_suite.py` that has not been committed.

## What is not in the repository

Datasets (`data/`), run outputs (`runs/`, `results/`), model weights (`weights/`, `pretrained_weights/`) and
checkpoints are not tracked (see `.gitignore`). The README of each folder states the files it expects and where to
put them.

## DiffFPR-CDP (released-code DDPM)

> Layout note. This release was written for the folder `release/difffpr_cdp_ddpm/`; in this repository its
> files sit at the root (`scripts/run_table2_column1.sh`, `src/difffpr_cdp/`). The launcher derives its default
> data, checkpoint and output paths from the original layout, so pass the three paths explicitly:
> `bash scripts/run_table2_column1.sh DATA_DIR CHECKPOINT OUTPUT_DIR`.

Minimal implementation of the diffusion baseline used for coded diffraction
phase retrieval (CDP). Report this method as **DiffFPR-CDP adaptation
(released-code DDPM)**: it preserves DiffFPR's frozen FFHQ diffusion model and
released 1000-step DDPM trajectory, while replacing the original measurement
model and projections with the matched CDP forward/adjoint operator, amplitude
replacement, and unit-modulus phase projection.

The fixed evaluation setting is FFHQ-256, 500 validation images, one uniform
phase mask, one snapshot, 30 dB SNR, one RAAR update per diffusion step, and
`beta=0.75`. This configuration produced **33.58 +/- 4.00 dB** phase PSNR
(mean +/- population SD) for Table 2, column 1.

### Run

Requirements: Python 3.10+, PyTorch, NumPy, and Pillow.

Place the FFHQ validation split at `data/ffhq256/validation/` and the official
DiffFPR checkpoint at `pretrained_weights/ffhq_10m.pt`. The checkpoint must have
SHA256 `81d535743156ec6be34d8668e6920da94f0614074d7793a16c8fa9e306237faa`.

From the repository root, run:

```bash
bash release/difffpr_cdp_ddpm/scripts/run_table2_column1.sh
```

Optional positional arguments are `DATA_DIR`, `CHECKPOINT`, and `OUTPUT_DIR`:

```bash
bash release/difffpr_cdp_ddpm/scripts/run_table2_column1.sh \
  /path/to/ffhq256 /path/to/ffhq_10m.pt /path/to/output
```

The run writes per-image metrics to `per_sample.csv` and the aggregate result
to `report.json`. It can resume from completed images.

### Source

`src/difffpr_cdp/` contains the CDP integration and command-line runner.
`src/difffpr_cdp/guided_diffusion/` is the required inference subset of
[OpenAI Guided Diffusion](https://github.com/openai/guided-diffusion), retained
under its MIT license. The adaptation follows
[Chilie/DiffFPR](https://github.com/Chilie/DiffFPR); the pretrained checkpoint
is external and is not redistributed here.
