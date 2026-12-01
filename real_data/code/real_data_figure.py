"""Result figures for the CXIDB-175 real-data experiment (10 held-out frames).

Three figures, written to real_data/runs/figures/:

* magnitude.png  -- reference and reconstructions for a few held-out frames (rows), plus a zoom on
  the finest spokes of the first frame; titles give that frame's magnitude PSNR / SSIM;
* phase.png      -- phase on bare glass (the only place it is defined) for the reference, AF + TV
  with the free-phase (passive) and the real non-negative object model, and the agents: the free
  phase carries noise that the known-phase model removes;
* training.png   -- retraining curve: 600-iteration validation PSNR, 24-iteration training reward,
  and the share of each update template chosen during validation, per epoch.

Every estimate is aligned to the reference with real_data_common.register_and_score (scoring v2)
and shown on a common gray scale inside the probe support.

Usage (from the repository root):
    python real_data/code/real_data_figure.py
    python real_data/code/real_data_figure.py --frames 168 6 250 --kind magnitude
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from real_data_common import register_and_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "real_data" / "runs"
OUT = RUNS / "figures"

# (run folder relative to RUNS, column title)
MAGNITUDE_METHODS = [
    ("real_data_trained_v2_realnonneg", "APR (retrained)"),
    ("real_data_baselines_realnonneg/af_tv", "AF + TV"),
    ("real_data_random_policy_v2", "Random switching"),
    ("real_data_baselines_realnonneg/unrolled_raf", "Unrolled RAF"),
    ("real_data_baselines_realnonneg/af", "AF"),
    ("real_data_rpi_baseline", "cdtools RPI"),
    ("real_data_bg_trained_scratch", "APR, first run\n(free phase)"),
]
PHASE_METHODS = [
    ("real_data_baselines/af_tv", "AF + TV\nfree phase"),
    ("real_data_baselines_realnonneg/af_tv", "AF + TV\nknown phase"),
    ("real_data_trained_v2_realnonneg", "APR (retrained)\nknown phase"),
    ("real_data_bg_trained_scratch", "APR, first run\nfree phase"),
]
SOLVER_COLORS = {"amplitude_flow": "#2a78d6", "rpi_adam": "#eb6834", "unrolled_raf": "#1baf7a"}  # validated slots 1-3
SOLVER_LABELS = {"amplitude_flow": "Amplitude flow", "rpi_adam": "RPI (Adam)", "unrolled_raf": "Unrolled RAF"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(run: str, frame: int):
    path = RUNS / run / f"frame_{frame:03d}.npz"
    return np.load(path) if path.exists() else None


def crop_box(support: np.ndarray):
    rows, cols = np.where(support)
    return np.s_[rows.min(): rows.max() + 1, cols.min(): cols.max() + 1]


def finest_window(ref: np.ndarray, support: np.ndarray, size: int = 110):
    """Window (inside the support) with the most fine detail of the reference magnitude."""
    from scipy.ndimage import uniform_filter

    amp = np.abs(ref)
    gy, gx = np.gradient(amp / np.percentile(amp[support], 95))
    density = uniform_filter(np.hypot(gx, gy) * support, size=size)
    inside = uniform_filter(support.astype(float), size=size) > 0.999
    r, c = np.unravel_index(np.argmax(np.where(inside, density, -1)), amp.shape)
    return np.s_[r - size // 2: r + size // 2, c - size // 2: c + size // 2]


def style(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def magnitude_figure(frames: list[int], out: Path, methods=None, title: str | None = None, zoom_center=None,
                     notes: dict | None = None, suptitle: bool = True) -> None:
    """zoom_center: (row, col) of the zoom window on the first frame; default: its finest spokes.
    notes: {(run, frame): text} appended to that panel's scores (e.g. the iteration of a best iterate).
    suptitle: False for paper figures (the caption replaces the title)."""
    methods = [m for m in (methods or MAGNITUDE_METHODS) if (RUNS / m[0]).exists()]
    n_cols = len(methods) + 1
    fig, axes = plt.subplots(len(frames) + 1, n_cols, figsize=(2.15 * n_cols, 2.35 * (len(frames) + 1)),
                             squeeze=False, facecolor="white")
    zoom = zoom_ref = None
    for i, frame in enumerate(frames):
        base = next(load(m, frame) for m, _ in methods if load(m, frame) is not None)
        ref, sup = base["reference"], base["support"].astype(bool)
        level = np.percentile(np.abs(ref[sup]), 95)
        box = crop_box(sup)
        mask = np.where(sup, 1.0, np.nan)
        show = dict(cmap="gray", vmin=0, vmax=1.05, interpolation="nearest")
        if i == 0:
            zoom = finest_window(ref, sup) if zoom_center is None else np.s_[
                zoom_center[0] - 55: zoom_center[0] + 55, zoom_center[1] - 55: zoom_center[1] + 55]
            zoom_ref = np.abs(ref[zoom]) / level
        axes[i, 0].imshow((np.abs(ref) / level * mask)[box], **show)
        axes[i, 0].set_ylabel(f"frame {frame}" + (" (single shot)" if frame == 168 else ""), fontsize=9, color=INK)
        if i == 0:
            axes[i, 0].set_title("Reference\n(ptychography)", fontsize=9, color=INK)
            r0, c0 = zoom[0].start - box[0].start, zoom[1].start - box[1].start
            axes[i, 0].add_patch(plt.Rectangle((c0, r0), zoom[1].stop - zoom[1].start, zoom[0].stop - zoom[0].start,
                                               fill=False, edgecolor="#eb6834", linewidth=1.2))
        for j, (run, name) in enumerate(methods, start=1):
            ax = axes[i, j]
            data = load(run, frame)
            if data is None:
                ax.text(0.5, 0.5, "not run", ha="center", va="center", fontsize=8, color=INK2)
                continue
            s = register_and_score(data["estimate"], ref, sup)
            est = np.abs(s["aligned"]) / level
            ax.imshow((est * mask)[box], **show)
            label = f"{s['magnitude_psnr_db']:.2f} dB / {s['magnitude_ssim']:.2f}"
            if notes and (run, frame) in notes:
                label += f"\n{notes[(run, frame)]}"
            ax.set_title(f"{name}\n{label}" if i == 0 else label, fontsize=8.5, color=INK)
            if i == 0:
                axes[-1, j].imshow(est[zoom], **show)
    axes[-1, 0].imshow(zoom_ref, cmap="gray", vmin=0, vmax=1.05, interpolation="nearest")
    axes[-1, 0].set_ylabel(f"zoom, frame {frames[0]}", fontsize=9, color=INK)
    for ax in axes.ravel():
        style(ax)
    if suptitle:
        fig.suptitle(title or "CXIDB-175 held-out frames: object magnitude (flat start, 600 iterations; titles: "
                     "magnitude PSNR / SSIM)", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def phase_figure(frame: int, out: Path) -> None:
    methods = [m for m in PHASE_METHODS if load(m[0], frame) is not None]
    base = load(methods[0][0], frame)
    ref, sup = base["reference"], base["support"].astype(bool)
    amp = np.abs(ref)
    glass = sup & (amp > 0.5 * np.percentile(amp[sup], 95))
    box = crop_box(sup)
    ref_phase = np.angle(ref * np.exp(-1j * np.angle(np.sum(ref[glass]))))
    panels = [("Reference", ref_phase, None)]
    for run, name in methods:
        s = register_and_score(load(run, frame)["estimate"], ref, sup)
        aligned = s["aligned"]
        panels.append((name, np.angle(aligned * np.exp(-1j * np.angle(np.sum(aligned[glass])))),
                       s["phase_rms_glass_rad"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 3.3), facecolor="white")
    background = np.where(sup & ~glass, 0.0, np.nan)  # chrome: neutral gray, outside: white
    im = None
    for ax, (name, phase, rms) in zip(axes, panels):
        ax.imshow(background[box], cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
        im = ax.imshow(np.where(glass, phase, np.nan)[box], cmap="coolwarm", vmin=-0.5, vmax=0.5,
                       interpolation="nearest")
        ax.set_title(name if rms is None else f"{name}\nRMS error {rms:.2f} rad", fontsize=9, color=INK)
        style(ax)
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("phase on glass (rad)", fontsize=9, color=INK2)
    cbar.ax.tick_params(labelsize=8, colors=INK2)
    fig.suptitle(f"Phase on bare glass, frame {frame} (chrome in gray: phase undefined). The specimen's phase is "
                 "flat; a free phase only carries noise.", fontsize=10, color=INK)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def training_figure(history_path: Path, out: Path, references: dict) -> None:
    history = json.loads(history_path.read_text(encoding="utf-8"))
    val = [(r["epoch"], r["val_magnitude_psnr_db"]) for r in history if "val_magnitude_psnr_db" in r]
    train = [(r["epoch"], r["train_final_psnr_db"]) for r in history if "train_final_psnr_db" in r]
    shares = {k: [] for k in SOLVER_COLORS}
    for r in history:
        counts = r.get("val_solver_counts")
        if counts:
            total = sum(counts.values())
            for k in shares:
                shares[k].append((r["epoch"], 100 * counts.get(k, 0) / total))
    best = max(val, key=lambda t: t[1])

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), facecolor="white")
    ax = axes[0]
    ax.plot(*zip(*val), color="#2a78d6", linewidth=2, marker="o", markersize=4)
    ax.plot(*best, marker="o", markersize=9, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.2)
    ax.text(best[0] + 2.5, best[1], f"selected: epoch {best[0]}, {best[1]:.2f} dB", fontsize=8.5, color=INK,
            va="center")
    ax.text(val[0][0] + 0.2, val[0][1] - 0.08, f"untrained policy:\n{val[0][1]:.2f} dB", fontsize=8.5, color=INK2,
            va="top")
    ax.set_title("Validation PSNR (600 iterations, 10 calibration frames)", fontsize=9.5, color=INK)
    ax.set_ylabel("magnitude PSNR (dB)", fontsize=9, color=INK2)
    ax = axes[1]
    ax.plot(*zip(*train), color="#2a78d6", linewidth=2, marker="o", markersize=4)
    ax.set_title("Training reward (24-iteration rollouts)", fontsize=9.5, color=INK)
    ax.set_ylabel("final PSNR in training (dB)", fontsize=9, color=INK2)
    ax = axes[2]
    for k, pts in shares.items():
        ax.plot(*zip(*pts), color=SOLVER_COLORS[k], linewidth=2, label=SOLVER_LABELS[k])
        ax.annotate(SOLVER_LABELS[k], pts[-1], xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK)
    ax.set_title("Template chosen during validation (% of steps)", fontsize=9.5, color=INK)
    ax.set_ylabel("share of iterations (%)", fontsize=9, color=INK2)
    ax.set_xlim(right=ax.get_xlim()[1] + 4)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axes:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_xlabel("epoch", fontsize=9, color=INK2)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.tick_params(labelsize=8, colors=INK2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    note = "  |  ".join(f"{k}: {v:.2f} dB" for k, v in references.items())
    fig.suptitle(f"Retraining (real non-negative object model). Test frames: {note}", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def test_mean(run: str) -> float | None:
    path = RUNS / run / "scores_v2.json"
    return json.loads(path.read_text(encoding="utf-8"))["mean"]["magnitude_psnr_db"] if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, nargs="+", default=[168, 6, 250],
                        help="Held-out frames (rows); the first one is also zoomed.")
    parser.add_argument("--phase-frame", type=int, default=168)
    parser.add_argument("--kind", nargs="+", default=["magnitude", "phase", "training"],
                        choices=["magnitude", "phase", "training"])
    parser.add_argument("--history", type=Path, default=RUNS / "real_data_train_v2" / "history.json")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if "magnitude" in args.kind:
        magnitude_figure(args.frames, OUT / "magnitude.png")
        print("saved", OUT / "magnitude.png")
    if "phase" in args.kind:
        phase_figure(args.phase_frame, OUT / "phase.png")
        print("saved", OUT / "phase.png")
    if "training" in args.kind and args.history.exists():
        refs = {"APR (retrained)": test_mean("real_data_trained_v2_realnonneg"),
                "AF + TV": test_mean("real_data_baselines_realnonneg/af_tv"),
                "random switching": test_mean("real_data_random_policy_v2")}
        training_figure(args.history, OUT / "training.png", {k: v for k, v in refs.items() if v is not None})
        print("saved", OUT / "training.png")


if __name__ == "__main__":
    main()
