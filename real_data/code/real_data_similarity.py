"""How similar are the training objects and measurements to the real CXIDB-175 test data?

Object domain (inside the scoring support): chrome fraction and level, glass uniformity, edge
density, spatial-frequency content of the magnitude, and phase on glass. Compared: the
ptychographic reference of the 10 held-out frames vs the synthetic training targets.

Measurement domain (background-subtracted counts on the detector): total counts, radial energy
distribution, speckle contrast, fraction of bright pixels. Compared: the 10 real held-out frames,
the reference objects pushed through the calibrated model (+ fitted noise), and the synthetic
targets pushed through the same model (what the agent is trained on).

Usage (from the repository root): python real_data/code/real_data_similarity.py
Writes real_data/runs/real_data_similarity.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import real_data_setup  # noqa: E402
from real_data_finetune_agent import simulate_counts  # noqa: E402
from real_data_synthetic_targets import make_target  # noqa: E402

OUT = real_data_setup.ROOT / "real_data" / "runs" / "real_data_similarity.json"
N_SYNTH = 200


def object_stats(x: np.ndarray, sup: np.ndarray) -> dict:
    amp = np.abs(x)
    # Glass level: 95th percentile of the brighter half of the support (robust when chrome dominates).
    bright = amp[sup] > 0.5 * amp[sup].max()
    level = np.percentile(amp[sup][bright], 95)
    a = amp / level
    glass, chrome = sup & (a > 0.5), sup & (a < 0.5)
    gy, gx = np.gradient(a)
    grad = np.hypot(gx, gy)
    # Spatial-frequency content of the magnitude inside the support (Hann-like apodization).
    win = sup.astype(float)
    m = (a - a[sup].mean()) * win
    p = np.abs(np.fft.fftshift(np.fft.fft2(m))) ** 2
    n = a.shape[0]
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(n)), np.fft.fftshift(np.fft.fftfreq(n)), indexing="ij")
    fr = np.hypot(fx, fy)
    ph = np.angle(x[glass] * np.conj(np.mean(x[glass] / np.abs(x[glass]).clip(1e-12))))
    return {
        "chrome_fraction": float(chrome.sum() / sup.sum()),
        "chrome_level": float(np.median(a[chrome])) if chrome.sum() > 100 else float("nan"),
        "glass_uniformity_std": float(np.std(a[glass])) if glass.sum() > 100 else float("nan"),
        "edge_density": float(np.mean(grad[sup] > 0.1)),
        "power_above_0.05": float(p[fr > 0.05].sum() / p.sum()),
        "power_above_0.15": float(p[fr > 0.15].sum() / p.sum()),
        "phase_std_glass_rad": float(np.std(ph)),
    }


def measurement_stats(counts: np.ndarray) -> dict:
    n = counts.shape[0]
    yy, xx = np.indices(counts.shape)
    r = np.hypot(yy - n / 2, xx - n / 2)
    pos = counts.clip(0.0, None)
    total = pos.sum()
    ann = (r > 100) & (r < 300)
    return {
        "total_counts": float(counts.sum()),
        **{f"energy_r<{rad}": float(pos[r < rad].sum() / total) for rad in (25, 50, 100, 200, 400)},
        "speckle_contrast_100_300": float(counts[ann].std() / max(counts[ann].mean(), 1e-12)),
        "fraction_pixels_>10": float(np.mean(counts > 10)),
        "fraction_negative": float(np.mean(counts < 0)),
    }


def summarize(rows: list[dict]) -> dict:
    return {k: [float(np.nanmean([r[k] for r in rows])), float(np.nanstd([r[k] for r in rows]))] for k in rows[0]}


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup = real_data_setup.prepare(device=dev, background_model="additive")
    op = setup.operator(torch.float32, torch.complex64, dev, with_background=True)
    sup = setup.support_score
    gen = torch.Generator(device=dev)
    gen.manual_seed(0)
    rng = np.random.default_rng(0)

    obj_real, obj_syn, meas_real, meas_refsim, meas_syn = [], [], [], [], []
    for idx in setup.split["heldout"]:
        ref = setup.reference(idx)
        obj_real.append(object_stats(ref, sup))
        meas_real.append(measurement_stats(setup.measured(idx, clip=False)))
        x = torch.as_tensor(ref.reshape(1, -1), dtype=torch.complex64, device=dev)
        meas_refsim.append(measurement_stats(simulate_counts(setup, op, x, gen, clip=False).cpu().numpy()[0, 0]))
    proj = torch.as_tensor(setup.support_proj.reshape(1, -1), device=dev)
    for _ in range(N_SYNTH):
        t = make_target(setup.n_obj, rng)
        obj_syn.append(object_stats(t * setup.support_proj, sup))
        x = torch.as_tensor(t.reshape(1, -1), device=dev).to(torch.complex64) * proj
        meas_syn.append(measurement_stats(simulate_counts(setup, op, x, gen, clip=False).cpu().numpy()[0, 0]))

    result = {
        "object": {"real_reference": summarize(obj_real), "synthetic_training": summarize(obj_syn)},
        "measurement": {"real_frames": summarize(meas_real), "reference_through_model": summarize(meas_refsim),
                        "synthetic_through_model": summarize(meas_syn)},
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for domain, groups in result.items():
        names = list(groups)
        print(f"\n{domain.upper()}: " + " | ".join(names))
        for k in groups[names[0]]:
            print(f"  {k:28s} " + " | ".join(f"{groups[g][k][0]:10.4g} ± {groups[g][k][1]:<9.3g}" for g in names))


if __name__ == "__main__":
    main()
