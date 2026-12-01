"""Two checks on what limits single-frame reconstruction of CXIDB-175 (10 held-out frames).

A. Data consistency. With the data term the methods minimize (background-aware amplitude loss),
   does the measured frame fit the ptychographic reference better than the reconstructions?
   The reference is given its best sub-pixel shift and scale (its position is unrefined for the
   held-out frames). Then the chrome of the shifted reference is raised step by step: if the loss
   decreases, the single frame itself prefers brighter chrome than the reference.

B. Object model. The specimen has flat phase on glass (reference: about 0.06 rad), so it is a real,
   non-negative object up to the global phase -- the mirror image of the paper's phase-only
   objects (known modulus). Amplitude flow and AF + TV are run with the current passive constraint
   (|x| <= 1 on the support, phase free) and with a real non-negative constraint
   (x = e^{i phi} a, 0 <= a <= 1, phi = global phase re-estimated every iteration).

Usage (from the repository root): python real_data/code/real_data_theory_checks.py
Writes real_data/runs/real_data_theory_checks.json.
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
import real_data_background_fidelity  # noqa: E402
import real_data_object_model  # noqa: E402
from real_data_metrics_separate import score  # noqa: E402

OUT = real_data_setup.ROOT / "real_data" / "runs" / "real_data_theory_checks.json"
ACTIONS = {
    "AF": {"solver": "amplitude_flow", "likelihood": "amplitude", "prior": "none", "step_size": 1.0},
    "AF + TV": {"solver": "amplitude_flow", "likelihood": "amplitude", "prior": "tv_legacy", "step_size": 1.0,
                "prior_strength": 0.002},
}
CHROME_LEVELS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]


def main() -> None:
    setup = real_data_setup.prepare(device="cuda", background_model="additive")
    _, sw, cfg, _, _, dev, dt, cdt = real_data_setup.build_agent(
        setup.n_obj, 600, 0, "cuda", real_data_setup.CHECKPOINT, OUT.parent,
        extra_args=["--likelihood-portfolio", "amplitude", "--prior-portfolio", "none", "tv_legacy"],
        solver_names=["amplitude_flow"], load=False)
    real_data_background_fidelity.install(sw)
    support = torch.as_tensor(setup.support_proj)
    real_data_object_model.install(support, a_max=1.0, constraint="passive")
    op = setup.operator(dt, cdt, dev, with_background=True)
    n = setup.n_obj
    eps = 1e-8

    def loss(x_img: np.ndarray, y: torch.Tensor) -> float:
        x = torch.as_tensor(x_img.reshape(1, -1), dtype=cdt, device=dev)
        field = op.field(x)
        b = op.background
        res = torch.sqrt(field.abs().square() + b + eps) - torch.sqrt((y + b).clamp_min(0.0))
        return float(0.5 * res.square().mean())

    def shifted(img: np.ndarray, sh) -> np.ndarray:
        return np.fft.ifft2(fourier_shift(np.fft.fft2(img), sh))

    results = {"frames": []}
    for idx in setup.split["heldout"]:
        y_np, _ = setup.normalize(setup.measured(idx), "glass")
        y = torch.as_tensor(y_np, dtype=dt, device=dev).reshape(1, 1, setup.n_det, setup.n_det)
        ref = setup.reference(idx)
        row = {"frame": int(idx)}

        # A. Reference with its best shift and scale for this frame.
        fit = minimize(lambda p: loss(np.exp(p[2]) * shifted(ref, p[:2]), y), np.zeros(3), method="Nelder-Mead",
                       options={"xatol": 1e-3, "fatol": 1e-12, "maxiter": 400})
        ref_fit = np.exp(fit.x[2]) * shifted(ref, fit.x[:2])
        row["ref_shift_px"] = [float(v) for v in fit.x[:2]]
        row["ref_scale"] = float(np.exp(fit.x[2]))
        row["loss_reference"] = float(fit.fun)
        amp = np.abs(ref_fit)
        level = np.percentile(amp[setup.support_score], 95)
        chrome = (amp < 0.2 * level) & setup.support_proj
        glass_phase = np.exp(1j * np.angle(np.sum(ref_fit[setup.support_score & (amp > 0.5 * level)])))
        row["loss_reference_chrome"] = {
            str(c): loss(ref_fit + c * level * chrome * glass_phase, y) for c in CHROME_LEVELS}

        # B. Reconstructions with the passive and the real non-negative object constraint.
        for name, act in ACTIONS.items():
            for constraint in ("passive", "real_nonneg"):
                real_data_object_model.install(support, a_max=1.0, constraint=constraint)
                torch.manual_seed(0)
                with torch.no_grad():
                    x0 = real_data_setup.uniform_init(setup, 1, 1.0, cdt, dev)
                    x_hat, _ = sw.forward(x0, y, op, mode="fixed", controller=sw.controller, rollout=None,
                                          x_true=None, fixed_action=act, store_history=False)
                est = x_hat[0].reshape(n, n).cpu().numpy()
                m = score(est, ref, setup.support_score)
                row[f"{name} | {constraint}"] = {
                    "loss": loss(est, y),
                    **{k: m[k] for k in ("psnr_magnitude", "ssim_magnitude", "contrast_chrome_glass_est",
                                         "phase_rms_glass_rad", "complex_nrmse")},
                }
        results["frames"].append(row)
        print(f"frame {idx}: loss ref {row['loss_reference']:.3e} | " + " | ".join(
            f"{k} {v['loss']:.3e} / {v['psnr_magnitude']:.2f} dB" for k, v in row.items() if " | " in k), flush=True)

    frames = results["frames"]
    keys = [k for k in frames[0] if " | " in k]
    summary = {"loss_reference": float(np.mean([f["loss_reference"] for f in frames])),
               "loss_reference_chrome": {c: float(np.mean([f["loss_reference_chrome"][c] for f in frames]))
                                         for c in frames[0]["loss_reference_chrome"]}}
    for k in keys:
        summary[k] = {m: float(np.mean([f[k][m] for f in frames])) for m in frames[0][k]}
        summary[k]["loss_below_reference_frames"] = int(sum(f[k]["loss"] < f["loss_reference"] for f in frames))
    results["summary"] = summary
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
