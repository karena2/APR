# DiffFPR-CDP (released-code DDPM)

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

## Run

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

## Source

`src/difffpr_cdp/` contains the CDP integration and command-line runner.
`src/difffpr_cdp/guided_diffusion/` is the required inference subset of
[OpenAI Guided Diffusion](https://github.com/openai/guided-diffusion), retained
under its MIT license. The adaptation follows
[Chilie/DiffFPR](https://github.com/Chilie/DiffFPR); the pretrained checkpoint
is external and is not redistributed here.
