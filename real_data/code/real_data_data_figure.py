"""What is measured and what is reconstructed in the CXIDB-175 experiment (one held-out frame).

Panels: raw detector frame (what the camera records), calibrated background, probe amplitude
and phase (the randomized illumination), and the object (ptychographic reference) amplitude
and phase, i.e. the complex transmission that every method reconstructs from the single frame.

Usage (from the repository root):
    python real_data/code/real_data_data_figure.py --frame 168
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import real_data_setup  # noqa: E402

RUNS = real_data_setup.ROOT / "real_data" / "runs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", type=int, default=168)
    parser.add_argument("--out", type=Path, default=RUNS / "real_data_what_is_measured.png")
    args = parser.parse_args()

    setup = real_data_setup.prepare(background_model="additive")
    raw = setup.dataset.patterns[args.frame].detach().cpu().numpy().astype(np.float64)
    ref = setup.reference(args.frame)
    support = setup.support_score.astype(bool)
    probe = np.asarray(setup.probe0)
    rows, cols = np.where(support)
    box = np.s_[rows.min(): rows.max() + 1, cols.min(): cols.max() + 1]
    mask = np.where(support, 1.0, np.nan)[box]

    amp = np.abs(ref)
    glass = support & (amp > 0.5 * np.percentile(amp[support], 90))
    phase = np.angle(ref * np.exp(-1j * np.angle(np.mean(ref[glass]))))  # glass phase set to 0
    print(f"frame {args.frame}: raw counts {raw.min():.0f}..{raw.max():.0f}, background share "
          f"{setup.background.sum() / raw.sum():.0%}")
    print(f"object amplitude on support: {np.percentile(amp[support], 1):.2f}..{np.percentile(amp[support], 99):.2f} "
          f"(glass = 1); phase std on glass {phase[glass].std():.2f} rad, on chrome "
          f"{phase[support & ~glass].std():.2f} rad")

    fig, ax = plt.subplots(1, 6, figsize=(21, 3.9))
    im = ax[0].imshow(np.log10(np.clip(raw, 1, None)), cmap="magma")
    ax[0].set_title(f"MEASUREMENT: raw detector frame {args.frame}\n(1000x1000, log10 counts)")
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    im = ax[1].imshow(np.log10(np.clip(setup.background, 1, None)), cmap="magma")
    ax[1].set_title("Calibrated background\n(log10 counts)")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    im = ax[2].imshow(np.abs(probe), cmap="gray")
    ax[2].set_title("Probe amplitude\n(known, calibrated)")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    im = ax[3].imshow(np.angle(probe) * (np.abs(probe) > 0.2 * np.abs(probe).max()), cmap="twilight")
    ax[3].set_title("Probe phase (random zone plate)\n(known, calibrated)")
    fig.colorbar(im, ax=ax[3], fraction=0.046)
    im = ax[4].imshow(amp[box] * mask, cmap="gray", vmin=0, vmax=np.percentile(amp[support], 99.5))
    ax[4].set_title("OBJECT amplitude |x|\n(ptychographic reference, unknown)")
    fig.colorbar(im, ax=ax[4], fraction=0.046)
    im = ax[5].imshow(phase[box] * mask, cmap="twilight", vmin=-np.pi, vmax=np.pi)
    ax[5].set_title("OBJECT phase arg(x), rad\n(meaningless where chrome blocks light)")
    fig.colorbar(im, ax=ax[5], fraction=0.046)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("CXIDB-175: y = |F(P * U x)|^2 + b. The camera records the far-field speckle (left); "
                 "the star is the complex object x reconstructed from it.", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print("saved", args.out)


if __name__ == "__main__":
    main()
