"""Fit the measurement noise model on frames left out of the ptychographic calibration.

real_data_setup.prepare fits var = a * I + b on residuals of frames that were also used to build
the reference, which hides the model error (the reference was fitted to those very frames): on
the held-out frames the residual variance is 1.3-2.8x larger. This script uses the noise-fit
calibration (real_data_calibrate.py --noise-fit-frames 10), whose 10 noise-fit frames are neither
test frames nor part of its reference, so their residuals measure noise + model error at the level
a new frame actually has, without touching the test frames.

For each noise-fit frame the reference patch gets its best sub-pixel shift and intensity scale for
that frame (its scan position is unrefined, and per-frame brightness varies by about 4%), so the
residual is not inflated by the position or brightness error. The variance of the residual is then
fitted as var = a * I + b in bins of the predicted intensity I (counts).

Usage (from the repository root; after the noise-fit calibration):
    python real_data/code/real_data_noise_fit.py
Writes real_data/runs/real_data_calibration_noisefit/noise_model.json (read by real_data_train_agent.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import fourier_shift
from scipy.optimize import minimize

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import real_data_setup  # noqa: E402

NOISE_CALIB = real_data_setup.ROOT / "real_data" / "runs" / "real_data_calibration_noisefit"
N_BINS = 40


def binned_fit(pred: np.ndarray, resid: np.ndarray) -> tuple[float, float, list[dict]]:
    edges = np.quantile(pred, np.linspace(0, 1, N_BINS + 1))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (pred >= lo) & (pred < hi)
        if sel.sum() > 100:
            rows.append({"intensity": float(pred[sel].mean()), "variance": float(np.mean(resid[sel] ** 2))})
    a, b = np.polyfit([r["intensity"] for r in rows], [r["variance"] for r in rows], 1)
    return float(a), float(b), rows


def main() -> None:
    split = json.loads((NOISE_CALIB / "heldout.json").read_text(encoding="utf-8"))
    frames = split["noise_fit"]
    assert frames and not set(frames) & set(split["heldout"]), "noise-fit frames must exist and exclude test frames"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup = real_data_setup.prepare(NOISE_CALIB, device=dev, background_model="additive")
    op = setup.operator(torch.float32, torch.complex64, dev, with_background=True)
    b_op = op.background

    preds, resids, fits = [], [], []
    for idx in frames:
        counts = setup.measured(idx, clip=False)  # pattern - background, counts
        y = torch.as_tensor(counts / setup.c2, dtype=torch.float32, device=dev).reshape(b_op.shape)
        ref = setup.reference(idx)

        def candidate(p):
            return np.exp(p[2]) * np.fft.ifft2(fourier_shift(np.fft.fft2(ref), p[:2]))

        def loss(p):
            x = torch.as_tensor(candidate(p).reshape(1, -1), dtype=torch.complex64, device=dev)
            res = torch.sqrt(op.field(x).abs().square() + b_op + 1e-8) - torch.sqrt((y + b_op).clamp_min(0.0))
            return float(res.square().mean())

        fit = minimize(loss, np.zeros(3), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-12, "maxiter": 400})
        x = torch.as_tensor(candidate(fit.x).reshape(1, -1), dtype=torch.complex64, device=dev)
        pred = setup.c2 * op.intensity(x).double().cpu().numpy()[0, 0]
        preds.append(pred.ravel())
        resids.append((counts - pred).ravel())
        fits.append({"frame": int(idx), "shift_px": [float(v) for v in fit.x[:2]], "scale": float(np.exp(fit.x[2]))})
        print(f"frame {idx}: shift {np.round(fit.x[:2], 2)} px, amplitude scale {np.exp(fit.x[2]):.3f}", flush=True)

    a, b, rows = binned_fit(np.concatenate(preds), np.concatenate(resids))
    result = {
        "gain_a": max(a, 1e-6),
        "floor_b": max(b, 0.0),
        "raw_fit": {"a": a, "b": b},
        "frames": frames,
        "frame_fits": fits,
        "bins": rows,
        "calibration_frame_fit": {"gain_a": setup.calib_info["noise_model_counts"]["gain_a"],
                                  "floor_b": setup.calib_info["noise_model_counts"]["floor_b"],
                                  "note": "fitted by prepare() on frames used to build this calibration's reference"},
        "units": "detector counts, background-subtracted; var = gain_a * I + floor_b",
    }
    out = NOISE_CALIB / "noise_model.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"noise model on left-out frames: var = {result['gain_a']:.2f} * I + {result['floor_b']:.2f} "
          f"(calibration frames: {result['calibration_frame_fit']['gain_a']:.2f} * I + "
          f"{result['calibration_frame_fit']['floor_b']:.2f}) -> {out}")
    for r in rows[:: max(1, len(rows) // 8)]:
        model_cal = result["calibration_frame_fit"]["gain_a"] * r["intensity"] + result["calibration_frame_fit"]["floor_b"]
        print(f"  I = {r['intensity']:9.2f}: variance {r['variance']:10.1f} (calibration-frame model {model_cal:10.1f})")


if __name__ == "__main__":
    main()
