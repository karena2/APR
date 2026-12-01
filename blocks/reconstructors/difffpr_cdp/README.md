# DiffFPR-CDP adaptation

This module implements the complete DiffFPR inference structure using this
project's masked coded-diffraction forward/adjoint operator. It does **not**
replace the historical one-step `Local diffusion–RAAR adaptation` in
`baselines/B6_difffpr.py`.

The upstream method is [Chilie/DiffFPR](https://github.com/Chilie/DiffFPR),
audited at commit `a45ffe58f18fed8a63d3446600424e2b08733524`. The implementation
here is a clean reimplementation of Algorithms 1–2 from the ICML 2024 paper;
the upstream repository does not declare a license, so `main_pr.py` is not
copied.

## What is preserved

- the public 256×256 FFHQ diffusion architecture and checkpoint;
- a full reverse-diffusion trajectory (1000 steps by default);
- one inner RAAR update per diffusion step by default;
- damping of the data-consistent clean prediction by
  `sqrt(alpha_bar_t)`;
- the noisy-measurement RAAR value `beta=0.75`.

## What is adapted

- oversampled, unmasked RGB Fourier magnitudes are replaced by `CDPOperator`;
- RGB nonnegative images are replaced by grayscale unit-modulus phase objects;
- support/non-negativity projection is replaced by the benchmark's
  unit-modulus projection;
- all evaluation uses the same CDP masks, SNR convention, images, and metrics
  as APR. With one mask, amplitude replacement followed by `A^H` is an exact
  unitary projection; with multiple masks it is explicitly reported as
  tight-frame amplitude-replacement guidance rather than a metric projection.
- each invocation uses one deterministic diffusion trajectory per image. The
  ICML paper's oracle best-PSNR selection over three restarts is deliberately
  not used; paired experiment seeds must be reported as separate runs.

For those reasons, results must be reported as **DiffFPR-CDP adaptation**, not
as an exact reproduction of native DiffFPR.

## Paper/code discrepancy

The paper specifies DDIM, while the released `main_pr.py` sets DDPM and uses a
modified transition. The defensible paper protocol is the default:
`--sampling-mode paper_ddim`. The released transition remains available only
for an explicitly labelled sensitivity check via
`--sampling-mode released_code_ddpm`.

## Commands

Validate the protocol without loading the model or data:

```bash
bash rebuttal_baselines/run_difffpr_cdp.sh --dry-run
```

Run one complete 1000-step reconstruction:

```bash
bash rebuttal_baselines/run_difffpr_cdp.sh \
  --data-dir data/ffhq256 \
  --split validation \
  --max-samples 1 \
  --num-masks 1 \
  --mask-design uniform_phase \
  --snr-db 30 \
  --seed 101 \
  --checkpoint weights/rebuttal/ffhq_10m.pt
```

The runner writes `report.json`, `per_sample.csv`, `operator_masks.pt`, and
optional figures/reconstructions. Model loading and checkpoint hashing are
excluded from per-image inference time; all diffusion calls and CDP `A/A^H`
evaluations are counted explicitly. The loader rejects a checkpoint unless it
matches the frozen FFHQ file SHA-256
`81d535743156ec6be34d8668e6920da94f0614074d7793a16c8fa9e306237faa`.
