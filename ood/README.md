# Frozen-policy ImageNet OOD evaluation

This protocol evaluates the already trained B12 controller without retraining,
adaptation, or OOD-specific tuning. ImageNet-1K validation is used because it is
the standard diverse, non-face dataset in diffusion-prior inverse-problem work,
including nonlinear phase retrieval.

It separates:

1. **Content OOD:** ImageNet versus FFHQ at the training grid of 256.
2. **Grid-dimension transfer:** FFHQ at 128, 256, and 512.

The optional full protocol also evaluates ImageNet at all three dimensions.
The term "grid-dimension transfer" is deliberate: resizing an input to 512 tests
whether the frozen reconstruction policy and its modular solver library operate
at a new dimension. It does not necessarily add native high-frequency detail.

## Fixed protocol

- Frozen B12 controller and frozen B8A learned-action checkpoint.
- 100 fixed validation images per evaluated condition.
- ImageNet subset: 100 distinct classes, one image per class.
- 1 target-grid mask drawn from the same `uniform_phase` distribution.
- Mask/measurement seed 0, SNR 30 dB, and 600 reconstruction actions.
- Stochastic policy evaluation, matching the reported APR protocol.
- Externally fixed action RNG (`202604 + chunk start`) for a reproducible action
  stream on the same software/hardware stack, without changing B12 itself.
- No OOD retraining, adaptation, early stopping changes, or tuning.
- Runs are chunked in groups of 10 and resume at condition-chunk granularity.

Each image receives a deterministic but different noise realization because the
existing evaluator uses `seed + sample_index`. The target-grid masks remain fixed
within each condition. ImageNet uses the same grayscale conversion and bicubic
square resize as the original experiments; no new crop or preprocessing logic is
introduced.

## Direct ImageNet comparison against every Table-2 baseline

The reviewer-ready comparison uses exactly the first 20 images of the prepared
ImageNet bank (20 distinct classes), the first 20 already-computed APR rows, and
all 20 baseline rows from the main paper comparison. It does not tune or train
on ImageNet. Every method uses one uniform-phase snapshot, 30 dB SNR,
measurement seed zero, FP32, and the submitted 600-iteration or frozen-layer
configuration.

Run on the RTX 3090:

```bash
bash ood/run_3090_imagenet_baselines.sh
```

The runner is resumable in five-image chunks. A complete run contains 400 new
baseline reconstructions and then writes:

- `runs/ood/baselines/imagenet20/imagenet20_results.{csv,json,tex}`;
- `runs/ood/baselines/imagenet20/imagenet20_response_values.tex`;
- a hash-complete `run_manifest.json`.

`reviewer_responses.tex` imports the numerical paragraph and full table only
after those generated artifacts exist. Standard/Bregman learned checkpoints
keep all learned parameters frozen. Their transfer checkpoint changes only the
serialized snapshot count from four to one; for fixed-mask NCAF it retains the
first frozen mask, which is the common seed-zero benchmark mask on CUDA.

### Paired FFHQ-20 resolution baselines

APR does not need to be rerun: the first 20 paired FFHQ samples at 256 and 512
already exist under `runs/ood/b12/minimal`.  To evaluate the frozen compact
baseline panel (TWF, prior-enabled Online-RED, custom unrolled amplitude flow,
and custom unfolded AP) on those exact images and grids, run:

```bash
bash ood/run_3090_ffhq_resolution_baselines.sh
```

The command is resumable in five-image chunks and generates
`runs/ood/baselines/ffhq20_resolution/ffhq20_resolution_results.{csv,json,tex,md}`
only after all 160 baseline evaluations are complete.  The 512 condition uses
resized FFHQ-256 sources and therefore supports a grid-transfer claim, not a
native-resolution-detail claim.

## Prepare ImageNet-1K validation on the other PC

Use the official ILSVRC2012 validation images. The preparation script supports:

- validation images already arranged in `n########/` class folders; or
- the official flat validation archive together with
  `ILSVRC2012_validation_ground_truth.txt` from the ILSVRC2012 devkit.

For a class-folder layout:

```bash
python ood/prepare_imagenet_subset.py \
  --source /path/to/imagenet/val \
  --output data/ood_imagenet100 \
  --num-images 100 \
  --copy
```

For the official flat validation archive:

```bash
python ood/prepare_imagenet_subset.py \
  --source /path/to/ILSVRC2012_img_val \
  --ground-truth /path/to/ILSVRC2012_validation_ground_truth.txt \
  --output data/ood_imagenet100 \
  --num-images 100 \
  --copy
```

The exact class/image selection is saved in `subset_manifest.json`.

This workspace already contains an auditable 100-class subset at
`data/ood_imagenet100/`, extracted without re-encoding from the public
`NightMachinery/ImageNet1K-val-indexed` Parquet mirror at the exact revision and
shard hash recorded in its manifest. The downloaded source shard is retained
under `data/imagenet_hf_cache/nightmachinery/`. Consequently, after copying the
workspace to the GPU machine, no additional dataset download or path argument is
needed.

## Validate commands without using the GPU

```bash
python ood/run_ood.py \
  --ffhq-dir data/ffhq256 \
  --imagenet-dir data/ood_imagenet100 \
  --protocol minimal \
  --num-images 100 \
  --chunk-size 10 \
  --dry-run
```

## Recommended rebuttal run

On the RTX 3090 machine, the portable launcher prepares the auditable subset,
validates every command with a dry run, and then starts the serious minimal run:

```bash
bash ood/run_3090_minimal.sh
```

If the prepared subset is absent, pass an ImageNet validation directory. For
the official flat validation archive, also pass its ground-truth file:

```bash
bash ood/run_3090_minimal.sh \
  /path/to/ILSVRC2012_img_val \
  /path/to/ILSVRC2012_validation_ground_truth.txt
```

Equivalently, after preparing the subset manually:

```bash
python ood/run_ood.py \
  --ffhq-dir data/ffhq256 \
  --imagenet-dir data/ood_imagenet100 \
  --protocol minimal \
  --num-images 100 \
  --chunk-size 10 \
  --gpu 0
```

The minimal protocol evaluates four conditions (400 reconstructions):

- FFHQ at 128, 256, and 512.
- ImageNet at 256.

FFHQ-256 is rerun inside this protocol so the content contrast uses the same
sample count, measurement configuration, code revision, and runtime environment.
This is safer than importing an older result whose protocol may differ.

The complete factorial adds ImageNet 128 and 512:

```bash
python ood/run_ood.py \
  --ffhq-dir data/ffhq256 \
  --imagenet-dir data/ood_imagenet100 \
  --protocol full \
  --num-images 100 \
  --chunk-size 10 \
  --gpu 0
```

Rerunning the same command skips every complete chunk. The runner stops at the
first failed or malformed chunk and performs a CUDA preflight to prevent silent
CPU fallback. Use `--allow-cpu` only intentionally.

On Python 3.14, the standard-library population-standard-deviation routine
raises when a chunk contains a non-finite failed reconstruction. The RTX
launcher adds `ood/reporting_compat/` to `PYTHONPATH` so reporting ignores that
value only for its standard-deviation calculation. The original per-sample
`NaN` remains in the report and is counted as a failure; reconstruction code and
completed-chunk provenance are unchanged.

## Reviewer-ready outputs

The root `runs/ood/b12/minimal/` (or `runs/ood/b12/full/`) contains:

- `run_manifest.json`: exact commands, protocol, paths, and status.
- Per-chunk `ood_provenance.json`: action seed plus checkpoint, weight, and source
  hashes used to reject stale cached results.
- `ood_results.csv` and `ood_results.json`: condition-level statistics.
- `ood_contrasts.csv`: paired 128/512 versus 256 differences and the independent
  ImageNet-versus-FFHQ content contrast at 256.
- `ood_action_counts.csv`: selected solver, likelihood, and prior counts.
- `ood_results.tex`: reviewer-ready LaTeX table.
- `ood_response_values.tex`: generated numerical macros consumed directly by
  `response/reviewer_responses.tex`, so its R4 prose and table share one source.
- Per-condition `report.json`, `per_sample.csv`, and `action_trace.csv`.

The table reports mean and sample standard deviation. JSON/CSV files also contain
normal-approximation 95% confidence intervals. The rebuttal should report PSNR,
measurement residual, and the frozen-policy protocol together.
