# Agent Phase Retrieval (APR)

Code of the paper *Agent Phase Retrieval: Adaptive Optimization via Reinforcement Learning*
(K. Fonseca, E. Martinez, R. Jacome, H. Arguello).

Phase retrieval from coded diffraction patterns, `y = |A x|^2 + noise`, is solved as an iterative reconstruction in
which every iteration applies one operator of a library. APR trains a reinforcement-learning agent (PPO) that chooses,
at every iteration, the update rule (solver), the data-fidelity term, the prior and their continuous parameters.

## Contents

| Path | Content |
|---|---|
| `Agent/` | The agent: policy and PPO update (`controller.py`), the reconstruction loop that applies the selected operators (`switcher.py`), training and evaluation (`runner.py`). |
| `blocks/` | The library of operators: initializers (`init/`), solvers (`solvers/`), fidelity terms (`likelihoods/`), priors (`priors/`), and the DiffFPR-CDP reconstructor (`reconstructors/`). |
| `core/`, `config/`, `utils/` | Forward operator (`core/operator_cdp.py`), reconstruction state, configuration, metrics and I/O. |
| `baselines/` | One script per compared method (table below) and `B12_agentic_selector.py`, which trains and evaluates APR. |
| `Baseline_final.py` | Runs the main comparison: every method on one experimental condition. |
| `ablations/` | Ablations and controls of the agent, and the near-field sensing model. |
| `theory/` | Numerical experiments of the theory section: the toy contraction experiment and the advantage gap of the trained policy. |
| `tools/` | BSDS500 preparation, single-image runs and the cost profiler. |
| `scripts/download_weights.py` | Downloads, verifies and installs the trained weights. |
| `tests/` | Unit tests: `python -m unittest discover -s tests` from the repository root. |
| `webpage/` | Project page with the explainer video (static HTML; see `webpage/README.md`). |

Every command below is run from the repository root.

## Installation

Python 3.9 and the packages of `requirements.txt` (PyTorch 2.7, DeepInverse 0.3); install the PyTorch build that
matches your CUDA version first.

```bash
pip install -r requirements.txt
```

## Data

* **FFHQ-256.** `data/ffhq256/train/` and `data/ffhq256/validation/`, with 256 x 256 images. The paper uses the
  common split in which images `00000`-`00999` are the validation folder and the rest the training folder. Training
  uses the first 10,000 images of `train/` and the test set is the first 500 images of `validation/`.
* **BSDS500.** `python tools/prepare_bsds500.py` downloads it and writes `data/BSDS500/`.

Images are converted to grayscale `I` in `[0, 1]` and mapped to the phase object `x = exp(i (2 pi I - pi))`.

## Pretrained weights

```bash
python scripts/download_weights.py            # download, verify (SHA-256) and install
python scripts/download_weights.py --check    # verify the installed files
```

The archive (47 MB, 18 files listed in `weights_manifest.json`) is extracted at the repository root, where the
scripts look for the checkpoints:

| File | Content |
|---|---|
| `runs/baselines/B12_agentic_selector/controller.pt` | APR policy: 30 epochs, `L = 4` uniform-phase snapshots, 30 dB, FFHQ-256. |
| `runs/baselines/B8A_unrolled_raf/checkpoint.pt` | Unrolled RAF (12 layers): baseline and learned update of the APR library. |
| `runs/baselines/B8B_*`, `B9A_*`, `B9B_*`, `B10A_*`, `B10B_*` | The other unrolled baselines and their Bregman-initialized variants. |
| `runs/baselines/B14A_tfpnp_learned_L4/checkpoint.pt` | TFPnP with its learned actor. |
| `runs/baselines/B11A_tfpnp/checkpoint.pt` | Settings of the TFPnP proximal surrogate. |
| `ablations/weights/A0..A6_*/controller.pt` | Controllers of the ablation study (10 epochs each). |
| `ablations/weights/B8A_unrolled_raf/checkpoint.pt` | Unrolled RAF, a second training run with the same settings: the learned update with which the ablation controllers were trained. |
| `runs/baselines/B12_agentic_selector/operator_masks.pt` | Coded masks of the APR training run, used by `theory/`. |

All of them were trained with `L = 4` uniform-phase snapshots at 30 dB on FFHQ-256. Training a method writes its
checkpoint to the same folder as the released one; pass another `--save-dir` to keep the released file.

Third-party weights are not redistributed:

* **DRUNet** is downloaded by DeepInverse the first time a prior uses it.
* **DDPM FFHQ checkpoint** of DiffFPR (`ffhq_10m.pt`, SHA-256
  `81d535743156ec6be34d8668e6920da94f0614074d7793a16c8fa9e306237faa`): get it from the links of the
  [DiffFPR](https://github.com/Chilie/DiffFPR) repository and place it at `pretrained_weights/ffhq_10m.pt`.

## Quick start

Evaluate the released APR policy on the first 10 test images, one uniform-phase snapshot, 30 dB, 600 iterations:

```bash
python Baseline_final.py --methods B12 --num-masks 1 --snr-db 30 --max-samples 10 --eval-batch-size 1 \
    --save-dir runs/quickstart
```

## Training

The defaults of the training scripts are the settings of the paper (`L = 4` uniform-phase snapshots, 30 dB, the
first 10,000 FFHQ-256 training images). Each script trains and then evaluates; `--eval-only --checkpoint FILE`
skips the training.

```bash
# Unrolled RAF (30 epochs): a baseline and the learned update of the APR library
python baselines/B8A_unrolled_raf.py --save-dir runs/my_unrolled_raf

# APR policy (PPO, 30 epochs, rollouts of 24 iterations)
python baselines/B12_agentic_selector.py --save-dir runs/my_apr \
    --learned-action-checkpoint runs/my_unrolled_raf/checkpoint.pt

# the other trainable baselines
python baselines/B9A_unrolled_mask_pr.py --save-dir runs/my_fixed_mask_unrolled
python baselines/B10A_hionet_ap.py --save-dir runs/my_hionet_ap
python baselines/B14A_tfpnp_learned.py --num-masks 4 --save-dir runs/my_tfpnp_actor
```

Without `--save-dir`, a script writes to `runs/baselines/<method>/`, replacing the released checkpoint.

## Reproducing the paper

### Main comparison

`Baseline_final.py` runs every method on one condition and writes one folder per method (`report.json`,
`per_sample.csv`) and `comparison_table.csv`. The seven conditions of the table:

```bash
python Baseline_final.py --num-masks 1 --snr-db 30                              # FFHQ, L = 1, 30 dB
python Baseline_final.py --num-masks 1 --snr-db 25                              # 25 dB
python Baseline_final.py --num-masks 1 --snr-db 30 --mask-design binary_j       # binary masks
python Baseline_final.py --num-masks 1 --snr-db 30 --mask-design gaussian       # Gaussian masks
python Baseline_final.py --num-masks 2 --snr-db 30                              # L = 2
python Baseline_final.py --num-masks 4 --snr-db 30                              # L = 4
python Baseline_final.py --num-masks 1 --snr-db 30 --data-dir data/BSDS500      # BSDS500
```

Add `--snr-db 20` for the severe-noise row of the generalization table, and `--methods B12,B12B` to run APR only
(`B12B` is APR with the Bregman spectral initializer). Two methods have their own runners:

```bash
# TFPnP with its learned actor (trained with L = 4; the actor runs all 30 iterations)
python baselines/B14A_tfpnp_learned_cross_L.py --train-num-masks 4 --adapt tile -- --num-masks 1 --snr-db 30 \
    --eval-only --no-eval-stop --max-samples 500 --checkpoint runs/baselines/B14A_tfpnp_learned_L4/checkpoint.pt \
    --save-dir runs/baselines/B14A_tfpnp_L4train_L1eval/tile_ffhq_uniform_30dB_nostop

# DiffFPR adapted to the CDP model, released-code DDPM sampler, 1000 steps
python baselines/B6F_difffpr_cdp_batched.py --data-dir data/ffhq256 --split validation --num-masks 1 --snr-db 30 \
    --mask-design uniform_phase --sampling-mode released_code_ddpm --diffusion-steps 1000 --inner-raar-steps 1 \
    --raar-beta 0.75 --seed 0 --batch-size 20 --max-samples 500 --save-dir runs/baselines/B6F_difffpr_cdp_ddpm
```

Notes on exact reproduction:

* **APR samples its actions and shares them across the images of an evaluation batch.** Per-image values
  therefore change with `--eval-batch-size`, and between runs unless the action stream is seeded (`--action-seed`
  of `Agent/runner.py` and `baselines/B12_agentic_selector.py`); means over the test set are stable. The runs of
  the main comparison were not seeded; the FFHQ conditions used `--eval-batch-size 10` (20 dB: 128) and BSDS500
  used 1. The ablation suite seeds the stream and evaluates one image per batch.
* **The unrolled networks** depend slightly on the evaluation batch (up to about 0.1 dB per image); the paper's
  runs used `--eval-batch-size 10`.
* **Robust ADMM** (`B4A`, `B4B`): the FFHQ conditions of the table, except 20 dB, were run with the LAD loss and
  `--admm-rho 0.1`; BSDS500 and 20 dB were run with the current defaults (Huber loss, `--robust-delta 0.02`,
  `--admm-rho 3.5`). To reproduce the former, run the scripts directly, e.g.
  `python baselines/B4A_robust_tv.py --num-masks 1 --snr-db 30 --max-iters 600 --max-samples 500 --robust-loss lad --admm-rho 0.1`.
* **DiffFPR** samples a diffusion trajectory; per-image values agree between runs to about 0.1 dB.

### Method identifiers

| Id | Method in the paper | Id | Method in the paper |
|---|---|---|---|
| `B1A`, `B1B` | PAP with null / Bregman initialization | `B8A`, `B8B` | Unrolled RAF / Bregman |
| `B2A`, `B2B` | TWF / Bregman TWF | `B9A`, `B9B` | Fixed-mask unrolled PR / Bregman |
| `B3A`, `B3B` | RAF / Bregman RAF | `B10A`, `B10B` | HIONet-style AP / Bregman |
| `B4A`, `B4B` | Robust ADMM / Bregman | `B11A` | TFPnP proximal (surrogate rule) |
| `B5A`, `B5B` | PhaseMax / Bregman | `B14A` | TFPnP, learned actor |
| `B6` | Local diffusion-RAAR adaptation (prior off) | `B6F` | DiffFPR, DDPM prior |
| `B7A`, `B7B` | Online RED (prior off) / Bregman | `B12`, `B12B` | APR (truncated / Bregman initializer) |

### Ablations, controls and the near-field model

See `ablations/README.md`. In short:

```bash
python ablations/code/run_agent_ablation_suite.py --weights-root ablations/weights    # released controllers
python ablations/code/run_agent_ablation_suite.py                                     # retrain A0-A6 first
python ablations/code/run_all_near_field_baselines.py                                 # near-field sensing model
```

### Theory section

See `theory/README.md`. In short:

```bash
python theory/code/toy_contraction.py                                  # toy contraction experiment and figures
python theory/code/agent_advantage_gap.py --images 20                  # advantage gap, reference condition
python theory/code/agent_advantage_gap.py --condition training --images 10
python theory/code/advantage_gap_figure.py theory/runs/agent_advantage_gap \
    theory/runs/agent_advantage_gap_training agent_advantage_gap.pdf
```

## Third-party code

* `blocks/difffpr_guided_diffusion/` is the inference subset of
  [OpenAI guided-diffusion](https://github.com/openai/guided-diffusion) (MIT license, kept in that folder).
* `blocks/reconstructors/difffpr_cdp/` reimplements the sampler of [DiffFPR](https://github.com/Chilie/DiffFPR) for
  the coded-diffraction model; see its README for what is preserved and what is adapted.
* `baselines/tfpnp_learned_common.py` ports the phase-retrieval task of
  [TFPnP](https://github.com/Vandermode/TFPnP) to this forward model; its docstring lists the adaptations.

## Citation

```bibtex
@misc{fonseca2026apr,
  title  = {Agent Phase Retrieval: Adaptive Optimization via Reinforcement Learning},
  author = {Fonseca, Karen and Martinez, Emmanuel and Jacome, Roman and Arguello, Henry},
  year   = {2026},
  note   = {Under review}
}
```
