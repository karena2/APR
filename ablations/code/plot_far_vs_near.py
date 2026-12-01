from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FAR = ROOT / "runs/baselines/Baseline_final/ffhq256_uniform_phase_snapshots1_snr30dB"
DEFAULT_NEAR = ROOT / "ablations/runs/near_field_all_baselines/ffhq256_uniform_phase_snapshots1_snr30dB"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot paired far-field and near-field PSNR for the same images."
    )
    parser.add_argument("--far-dir", type=Path, default=DEFAULT_FAR)
    parser.add_argument("--near-dir", type=Path, default=DEFAULT_NEAR)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "ablations/runs/far_vs_near_psnr.png",
    )
    parser.add_argument(
        "--near-label",
        default="Near field",
        help="Use a physical label such as 'Near field (670 nm, z=16 cm)'.",
    )
    return parser.parse_args()


def read_psnr(path: Path, samples: int) -> dict[int, float]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        int(row["sample_index"]): float(row["phase_psnr_db"])
        for row in rows[:samples]
    }


def main() -> None:
    args = parse_args()
    common_methods = sorted(
        {
            path.parent.name
            for path in args.far_dir.glob("B*/per_sample.csv")
        }
        & {
            path.parent.name
            for path in args.near_dir.glob("B*/per_sample.csv")
        },
        key=lambda name: (int("".join(c for c in name[1:] if c.isdigit())), name),
    )
    if not common_methods:
        raise FileNotFoundError("No matching baseline per_sample.csv files were found.")

    methods: list[str] = []
    far_means: list[float] = []
    near_means: list[float] = []
    for method in common_methods:
        far = read_psnr(args.far_dir / method / "per_sample.csv", args.samples)
        near = read_psnr(args.near_dir / method / "per_sample.csv", args.samples)
        indices = sorted(set(far) & set(near))[: args.samples]
        if not indices:
            continue
        methods.append(method)
        far_means.append(float(np.mean([far[index] for index in indices])))
        near_means.append(float(np.mean([near[index] for index in indices])))

    x = np.arange(len(methods))
    width = 0.39
    fig, ax = plt.subplots(figsize=(15, 6.5))
    far_bars = ax.bar(x - width / 2, far_means, width, label="Far field", color="#4472C4")
    near_bars = ax.bar(x + width / 2, near_means, width, label=args.near_label, color="#ED7D31")
    ax.set_ylabel("Mean phase PSNR (dB)")
    ax.set_xlabel("Baseline")
    ax.set_title(f"Far-field vs near-field reconstruction — same first {args.samples} FFHQ images")
    ax.set_xticks(x, methods, rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    ax.bar_label(far_bars, fmt="%.1f", padding=2, fontsize=7, rotation=90)
    ax.bar_label(near_bars, fmt="%.1f", padding=2, fontsize=7, rotation=90)
    fig.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")

    table_path = args.output.with_suffix(".csv")
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "far_psnr_db", "near_psnr_db", "near_minus_far_db"])
        for method, far, near in zip(methods, far_means, near_means):
            writer.writerow([method, far, near, near - far])

    print(args.output)
    print(args.output.with_suffix(".pdf"))
    print(table_path)


if __name__ == "__main__":
    main()
