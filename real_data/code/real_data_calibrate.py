"""Ptychographic probe calibration and reference reconstruction for CXIDB-175.

CXIDB-175 (Levitan et al., Opt. Express 2020) contains a 399-frame optical
ptychography scan of a chrome-on-glass Siemens star illuminated by a
randomized-zone-plate probe. The single-shot file is identical to scan frame
168, so a set of test frames (168 plus a random selection) is held out of the
ptychographic reconstruction. The reconstruction then provides

* the calibrated probe, needed by any single-frame forward model, and
* a reference object for scoring single-frame reconstructions of the
  held-out frames without leakage.

Outputs (in --out-dir):
    calibration.h5      full cdtools results (loadable with RPI.from_calibration)
    calibration.npz     probe, object, bases, translations, background
    heldout.json        held-out and training frame indices
    loss_history.csv    loss per epoch
    calibration.png     probe / object / loss quick-look figure

Usage (from the repository root; the reported calibration used 100 epochs per stage):
    python real_data/code/real_data_calibrate.py --epochs 100 100 100
    # noise-fit calibration: also leave out 10 calibration frames, whose residuals are then honest
    python real_data/code/real_data_calibrate.py --epochs 100 100 100 --noise-fit-frames 10 \
        --out-dir real_data/runs/real_data_calibration_noisefit
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

import cdtools
from cdtools.datasets import Ptycho2DDataset
from cdtools.models import FancyPtycho

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CXI = REPO / "real_data" / "data" / "CXIDB_ID_175" / "Optical_Data_ptycho.cxi"
DEFAULT_OUT = REPO / "real_data" / "runs" / "real_data_calibration"
SINGLE_SHOT_INDEX = 168  # Optical_Data_ss.cxi is an exact copy of this frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cxi", type=Path, default=DEFAULT_CXI)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-extra-heldout", type=int, default=9,
                        help="Random frames held out in addition to frame 168.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise-fit-frames", type=int, default=0,
                        help="Also leave out this many calibration frames (separate seed; the test frames are "
                             "unchanged). Their residuals measure noise + model error without leakage.")
    parser.add_argument("--n-modes", type=int, default=1,
                        help="Probe modes. 1 gives the coherent probe used by the CDP operator.")
    parser.add_argument("--epochs", type=int, nargs=3, default=[50, 50, 50],
                        help="Epochs for the three Adam stages.")
    parser.add_argument("--lrs", type=float, nargs=3, default=[0.02, 0.005, 0.001])
    parser.add_argument("--batch-sizes", type=int, nargs=3, default=[10, 30, 60])
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def select_frames(n_frames: int, n_extra: int, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    candidates = np.setdiff1d(np.arange(n_frames), [SINGLE_SHOT_INDEX])
    extra = rng.choice(candidates, size=n_extra, replace=False)
    heldout = sorted([SINGLE_SHOT_INDEX, *extra.tolist()])
    train = sorted(set(range(n_frames)) - set(heldout))
    return heldout, train


def save_quicklook(model: FancyPtycho, losses: list[float], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    probe = model.probe.detach().cpu().numpy()[0]
    obj = model.obj.detach().cpu().numpy()
    obj = obj[0] if obj.ndim == 3 else obj
    fig, ax = plt.subplots(1, 5, figsize=(25, 5))
    panels = [
        (np.abs(probe), "probe amplitude", "gray"),
        (np.angle(probe), "probe phase", "twilight"),
        (np.abs(obj), "object amplitude", "gray"),
        (np.angle(obj), "object phase", "twilight"),
    ]
    for a, (img, title, cmap) in zip(ax[:4], panels):
        im = a.imshow(img, cmap=cmap)
        a.set_title(title)
        plt.colorbar(im, ax=a, fraction=0.046)
    ax[4].semilogy(losses)
    ax[4].set_xlabel("epoch")
    ax[4].set_ylabel("loss")
    ax[4].set_title("ptychography loss")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    print(f"cdtools {getattr(cdtools, '__version__', '?')}, torch {torch.__version__}, device {args.device}")

    dataset = Ptycho2DDataset.from_cxi(str(args.cxi))
    n_frames = len(dataset)
    heldout, train = select_frames(n_frames, args.n_extra_heldout, args.seed)
    noise_fit = []
    if args.noise_fit_frames > 0:
        noise_fit = sorted(np.random.default_rng(args.seed + 1000).choice(train, size=args.noise_fit_frames,
                                                                         replace=False).tolist())
        train = sorted(set(train) - set(noise_fit))
    with open(args.out_dir / "heldout.json", "w", encoding="utf-8") as fh:
        json.dump({"single_shot_index": SINGLE_SHOT_INDEX, "heldout": heldout, "noise_fit": noise_fit,
                   "train": train, "seed": args.seed, "n_frames": n_frames}, fh, indent=2)
    print(f"{n_frames} frames: {len(train)} for calibration, held out {heldout}, noise-fit {noise_fit}")

    model = FancyPtycho.from_dataset(dataset, n_modes=args.n_modes, units="mm")
    model.to(device=args.device)
    dataset.get_as(device=args.device)

    losses: list[float] = []
    start = time.time()
    for stage, (n_ep, lr, bs) in enumerate(zip(args.epochs, args.lrs, args.batch_sizes), start=1):
        print(f"stage {stage}: {n_ep} epochs, lr={lr}, batch={bs}")
        for loss in model.Adam_optimize(n_ep, dataset, lr=lr, batch_size=bs, subset=train):
            losses.append(float(loss))
            print(f"  {model.report()}  [{time.time() - start:.0f} s]", flush=True)
        model.save_to_h5(str(args.out_dir / "calibration.h5"), dataset)

    with open(args.out_dir / "loss_history.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "loss"])
        writer.writerows(enumerate(losses, start=1))

    results = model.save_results(dataset)
    np.savez_compressed(
        args.out_dir / "calibration.npz",
        probe=results["probe"],
        obj=results["obj"],
        obj_basis=results["obj_basis"],
        probe_basis=results["probe_basis"],
        translations=results["translations"],
        original_translations=results["original_translations"],
        background=results["background"],
        wavelength=results["wavelength"],
        heldout=np.array(heldout),
    )
    save_quicklook(model, losses, args.out_dir / "calibration.png")
    print(f"done in {time.time() - start:.0f} s; results in {args.out_dir}")


if __name__ == "__main__":
    main()
