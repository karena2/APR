"""Score magnitude and phase separately for every saved CXIDB-175 reconstruction.

The reported metrics (real_data_common.register_and_score) align each estimate with a complex
least-squares scalar alpha = <e, r> / <e, e> and then compare |alpha e| with |r|. Phase errors
shrink |<e, r>|, so they also lower the "amplitude" PSNR. This script separates the two:

* magnitude: |e| is scaled by the real least-squares factor s = <|e|, |r|> / <|e|, |e|>, so the
  score depends on the magnitude only (PSNR, SSIM, and the chrome/glass contrast);
* phase: arg(e conj(r)) on bare glass (|r| above half the glass level, where the reference phase
  is defined), after
  removing the global phase (the only phase ambiguity of the problem); the residual of a fitted
  linear phase ramp is reported as well, to detect a ramp ambiguity;
* complex: the NRMSE after the complex scalar (unchanged, as reported).

Alignment: the reported scoring registers support-masked amplitudes with phase_cross_correlation,
which is not idempotent here (re-scoring an aligned estimate shifts it again, by up to 0.3 dB of
PSNR). This script instead finds the sub-pixel shift that minimizes the magnitude error directly
(Nelder-Mead from the cross-correlation estimate), so every method gets its best alignment.

Usage (from the repository root):
    python real_data/code/real_data_metrics_separate.py
Writes real_data/runs/real_data_metrics_separate.{csv,md}.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import fourier_shift

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from real_data_common import best_shift, support_ssim  # noqa: E402

RUNS = Path(__file__).resolve().parents[2] / "real_data" / "runs"
METHODS = [
    ("real_data_baselines/af_tv", "AF + TV"),
    ("real_data_baselines/af_drunet", "AF + DRUNet"),
    ("real_data_baselines/af", "AF"),
    ("real_data_baselines/rpi_adam", "RPI Adam"),
    ("real_data_rpi_baseline", "cdtools RPI"),
    ("real_data_baselines/unrolled_raf_rebuttal", "Unrolled RAF"),
    ("real_data_baselines/wf", "WF"),
    ("real_data_bg_frozen_apr_gradient_only", "B12 frozen, gradient templates"),
    ("real_data_bg_trained_scratch", "APR trained (synthetic)"),
    ("real_data_bg_trained_scratch_no_rpi_adam", "APR trained, rpi_adam hidden"),
]
GLASS = 0.5  # |r| above GLASS * (glass level) is glass, below CHROME * (glass level) is chrome;
CHROME = 0.2  # glass level = 95th percentile of |r| on the support (units differ between runs)


def wrap(a: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * a))


def score(est: np.ndarray, ref: np.ndarray, sup: np.ndarray) -> dict:
    shift = best_shift(est, ref, sup)
    est = np.fft.ifft2(fourier_shift(np.fft.fft2(est), shift))
    e, r = est[sup], ref[sup]
    peak = np.abs(r).max()

    # Reported definition (complex scalar), for comparison.
    alpha = np.vdot(e, r) / max(np.vdot(e, e).real, 1e-12)
    amp_c = np.abs(alpha * e)
    psnr_complex_scaled = 10 * np.log10(peak**2 / np.mean((amp_c - np.abs(r)) ** 2))
    nrmse = np.linalg.norm(alpha * e - r) / np.linalg.norm(r)

    # Magnitude only: real positive scale on |e|.
    ae, ar = np.abs(e), np.abs(r)
    s = float(ae @ ar / max(ae @ ae, 1e-12))
    psnr_mag = 10 * np.log10(peak**2 / np.mean((s * ae - ar) ** 2))
    ssim_mag = support_ssim(s * np.abs(est), np.abs(ref), sup, peak)
    level = np.percentile(ar, 95)
    glass, chrome = ar > GLASS * level, ar < CHROME * level
    contrast_est = float(np.median(s * ae[chrome]) / np.median(s * ae[glass]))
    contrast_ref = float(np.median(ar[chrome]) / np.median(ar[glass]))

    # Phase on glass, up to the global phase; then also up to a linear ramp.
    yy, xx = np.nonzero(sup)
    yy, xx = yy[glass], xx[glass]
    d = np.angle(e[glass] * np.conj(r[glass]))
    d = wrap(d - np.angle(np.mean(np.exp(1j * d))))
    rms_global = float(np.sqrt(np.mean(d**2)))
    design = np.stack([np.ones_like(xx, dtype=float), xx.astype(float), yy.astype(float)], axis=1)
    coef, *_ = np.linalg.lstsq(design, d, rcond=None)
    rms_ramp = float(np.sqrt(np.mean((d - design @ coef) ** 2)))
    ramp_rad = float(np.hypot(coef[1], coef[2]) * np.ptp(xx))  # phase change across the glass region
    est_phase_std = float(np.std(wrap(np.angle(e[glass]) - np.angle(np.mean(e[glass] / np.abs(e[glass]).clip(1e-12))))))
    return {
        "psnr_reported_complex_scale": psnr_complex_scaled,
        "psnr_magnitude": psnr_mag,
        "ssim_magnitude": ssim_mag,
        "contrast_chrome_glass_est": contrast_est,
        "contrast_chrome_glass_ref": contrast_ref,
        "phase_rms_glass_rad": rms_global,
        "phase_rms_glass_after_ramp_rad": rms_ramp,
        "phase_ramp_across_glass_rad": ramp_rad,
        "est_phase_std_glass_rad": est_phase_std,
        "complex_nrmse": float(nrmse),
        "scale_mag": s,
        "scale_complex_abs": float(abs(alpha)),
        "extra_shift_px": float(np.hypot(*shift)),
    }


def main() -> None:
    rows = []
    for run, label in METHODS:
        for path in sorted((RUNS / run).glob("frame_*.npz")):
            data = np.load(path)
            m = score(data["estimate"], data["reference"], data["support"].astype(bool))
            rows.append({"method": label, "frame": int(path.stem.split("_")[1]), **m})
    out_csv = RUNS / "real_data_metrics_separate.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    cols = [("psnr_reported_complex_scale", "Reported amp. PSNR", 2), ("psnr_magnitude", "Magnitude PSNR", 2),
            ("ssim_magnitude", "Magnitude SSIM", 3), ("contrast_chrome_glass_est", "Chrome/glass", 3),
            ("phase_rms_glass_rad", "Phase RMS glass (rad)", 2), ("phase_rms_glass_after_ramp_rad", "after ramp", 2),
            ("phase_ramp_across_glass_rad", "Ramp (rad)", 2), ("complex_nrmse", "Complex NRMSE", 3)]
    lines = ["| Method | N | " + " | ".join(c[1] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for _, label in METHODS:
        sel = [r for r in rows if r["method"] == label]
        if not sel:
            continue
        cells = [f"{np.mean([r[k] for r in sel]):.{d}f} ± {np.std([r[k] for r in sel]):.{d}f}" for k, _, d in cols]
        lines.append(f"| {label} | {len(sel)} | " + " | ".join(cells) + " |")
    ref_contrast = np.mean([r["contrast_chrome_glass_ref"] for r in rows])
    lines.append(f"\nReference chrome/glass magnitude ratio: {ref_contrast:.3f}")
    (RUNS / "real_data_metrics_separate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
