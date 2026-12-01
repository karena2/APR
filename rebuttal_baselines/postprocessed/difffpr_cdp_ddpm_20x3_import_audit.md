# Imported DiffFPR-CDP released-code DDPM 20×3 audit

The transferred raw artifacts contain 20 FFHQ validation images (`validation[600:620]`) under each of measurement seeds 101, 202, and 303. All 60 rows are complete and finite, use the official frozen checkpoint SHA-256 `81d535743156ec6be34d8668e6920da94f0614074d7793a16c8fa9e306237faa`, and report the frozen configuration: released-code DDPM, 1000 diffusion steps, one inner RAAR update, and $\beta=0.75$.

| Scope | PSNR (mean ± sample SD) | Median | Range | Residual | Time (s) | Peak GPU memory | <20 dB | Best logged at final step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 images × 3 seeds ($n=60$) | **34.16 ± 0.99** | 34.29 | [30.42, 35.57] | 0.0272 ± 0.0007 | 11.626 ± 0.059 | 631.3 ± 0.2 MB | **0/60** | **60/60** |

Each reconstruction uses 1000 denoiser calls, 1000 forward calls, 1000 adjoint calls, and 2000 total forward/adjoint evaluations. The masks are tensor-identical to the previously transferred paper-DDIM DiffFPR-CDP runs for every seed.

The execution hardware was an NVIDIA RTX PRO 6000 Blackwell Workstation Edition with PyTorch 2.11.0+cu128. Consequently, the runtime is disclosed but is not directly comparable with R3 rows timed on an RTX 3090. PSNR and operator counts remain paired and comparable.

The aggregate and acceptance-lock files were not transferred. The manifest embedded by the selection artifact matches the local manifest, and the raw reports are internally consistent, but the exact dirty source state from the execution machine cannot be reconstructed solely from these artifacts. Copy `rebuttal_baselines/difffpr_cdp_ddpm_20x3_lock.json` from the execution machine to complete provenance.

## Differences from native DiffFPR

| Component | Native method | This framework |
|---|---|---|
| Forward model | Oversampled unmasked RGB Fourier magnitudes with zero padding | One masked CDP snapshot, $A=FD$ |
| Observation | Noisy Fourier amplitude | Noisy intensity $|Ax|^2$ at 30 dB, square-rooted for amplitude replacement |
| Object | Real nonnegative RGB image | Grayscale complex unit-modulus phase object |
| Projection | Support/zero-padding, nonnegativity and Fourier magnitude | CDP amplitude replacement, $A^H$, and unit-modulus projection |
| Model interface | Native RGB | Phase-to-grayscale normalization, RGB replication, channel averaging, phase remapping |
| Preserved learned component | Public FFHQ diffusion model | Same frozen architecture and checkpoint; no fine-tuning |
| Sampler | Paper DDIM; released code DDPM | Both tested and disclosed; final row uses released-code DDPM |
| Restarts and metric | Native RGB protocol with reported restart selection | One trajectory per image/seed; no oracle selection; phase-aligned phase PSNR |

The transferred result must therefore be called **DiffFPR-CDP adaptation (released-code DDPM)**. Its 34.16 dB is not directly comparable to native DiffFPR paper PSNR because the sensing problem, object class, noise convention, and metric differ.
