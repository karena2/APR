"""Randomized probe imaging (RPI) baseline on the held-out CXIDB-175 frames.

RPI (Levitan et al., Opt. Express 2020) reconstructs a low-resolution object
from one diffraction pattern given the calibrated probe. This script runs the
cdtools RPI model on each held-out frame and scores it against the
ptychographic reference that never saw that frame.

Usage (from the repository root):
    python real_data/code/real_data_rpi_cdtools.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cdtools.models import RPI

from real_data_common import (
    CALIB_DIR,
    REPO,
    downsample_mask,
    fourier_resample,
    load_calibrated_model,
    load_dataset,
    probe_support,
    reference_patch,
    SCORE_KEYS,
    register_and_score,
    to_numpy,
)

DEFAULT_OUT = REPO / "real_data" / "runs" / "real_data_rpi_baseline"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib-dir", type=Path, default=CALIB_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--frames", type=int, nargs="*", default=None, help="Default: all held-out frames.")
    parser.add_argument("--obj-downsample", type=int, default=2, help="Object grid = probe grid / this factor.")
    parser.add_argument("--init", default="uniform", choices=["uniform", "random", "spectral"])
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--reg", type=float, default=0.0, help="L2 regularization factor on the object.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    model, results, split = load_calibrated_model(args.calib_dir)
    dataset = load_dataset()
    frames = args.frames if args.frames else split["heldout"]
    probe = np.asarray(results["probe"])
    probe0 = probe[0] if probe.ndim == 3 else probe
    support_hr = probe_support(probe0)
    obj_shape = (probe0.shape[0] // args.obj_downsample, probe0.shape[1] // args.obj_downsample)
    support_lr = downsample_mask(support_hr, obj_shape)

    calibration = {
        "wavelength": results["wavelength"],
        "obj_basis": results["obj_basis"],
        "probe": probe if probe.ndim == 3 else probe[None],
        "background": results["background"],
        "mask": to_numpy(dataset.mask) if dataset.mask is not None else np.ones(probe0.shape, dtype=bool),
    }

    rows = []
    for idx in frames:
        ref_hr = reference_patch(model, dataset, idx)
        ref_lr = fourier_resample(ref_hr, obj_shape)
        rpi = RPI.from_calibration(calibration, obj_size=obj_shape, initialization="uniform")
        if args.init == "spectral":
            rpi.init_obj("spectral", pattern=dataset.patterns[idx])
        elif args.init == "random":
            rpi.init_obj("random")
        rpi.to(device=args.device)
        dataset.get_as(device=args.device)
        start = time.time()
        reg = [args.reg] if args.reg > 0 else None
        for _ in rpi.Adam_optimize(args.iterations, dataset, lr=args.lr, subset=[idx], regularization_factor=reg):
            pass
        elapsed = time.time() - start
        est = to_numpy(rpi.obj)
        est = est[0] if est.ndim == 3 else est
        scores = register_and_score(est, ref_lr, support_lr)
        aligned = scores.pop("aligned")
        np.savez_compressed(args.out_dir / f"frame_{idx:03d}.npz", estimate=aligned, reference=ref_lr, support=support_lr)
        row = {"frame": int(idx), "time_s": elapsed, "final_loss": float(rpi.loss_history[-1]), **scores}
        rows.append(row)
        print(json.dumps(row), flush=True)
        dataset.get_as(device="cpu")

    summary = {
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "frames": rows,
        "scoring": "v2",
        "mean": {k: float(np.mean([r[k] for r in rows])) for k in (*SCORE_KEYS, "time_s")},
        "std": {k: float(np.std([r[k] for r in rows])) for k in SCORE_KEYS},
    }
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("mean:", json.dumps(summary["mean"]))


if __name__ == "__main__":
    main()
