#!/usr/bin/env python3
"""Generate reviewer-facing R3 curves from frozen baseline report artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "rebuttal_baselines/postprocessed/reviewer_ready_results.json"
DEFAULT_OUTPUT = ROOT / "response/figures"


DISPLAY = {
    "null_pap": "Null-init PAP port",
    "twf_inspired": "TWF-inspired",
    "raf_adapted": "RAF adaptation",
    "robust_admm": "Robust ADMM adaptation",
    "phasemax_style": "PhaseMax-style control",
    "custom_unrolled_af": "Custom unrolled AF",
    "fixed_mask_unrolled": "Custom fixed-mask unrolled",
    "custom_unfolded_ap": "Custom unfolded AP",
    "tuned_diffusion_raar_off": "RAAR control (prior off)",
    "tuned_diffusion_raar_on": "Diffusion-RAAR adaptation",
    "red_cdp_prior_off": "Online-RED adaptation (prior off)",
    "red_cdp_prior_on": "Online-RED adaptation (DRUNet)",
}

STYLES = {
    "null_pap": ("#7f7f7f", "--", "o"),
    "twf_inspired": ("#4d4d4d", "--", "s"),
    "raf_adapted": ("#969696", "--", "^"),
    "robust_admm": ("#636363", "--", "D"),
    "phasemax_style": ("#bdbdbd", "--", "v"),
    "custom_unrolled_af": ("#1f77b4", "-", "o"),
    "fixed_mask_unrolled": ("#2ca02c", "-", "s"),
    "custom_unfolded_ap": ("#6a3d9a", "-", "^"),
    "tuned_diffusion_raar_off": ("#ff9f1c", ":", "o"),
    "tuned_diffusion_raar_on": ("#d62728", "-", "o"),
    "red_cdp_prior_off": ("#8c564b", ":", "s"),
    "red_cdp_prior_on": ("#e377c2", "-", "s"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_points(results_path: Path) -> tuple[dict[str, list[dict]], dict]:
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    if not payload.get("complete"):
        raise ValueError("Reviewer-ready baseline postprocessing is not complete")

    all_points: dict[str, list[dict]] = {}
    bootstrap_replicates = int(payload["protocol"]["bootstrap_replicates"])
    rng = np.random.default_rng(int(payload["protocol"]["bootstrap_seed"]))
    for method_id, method in payload["methods"].items():
        if not method.get("r3"):
            continue
        rows_by_iteration: dict[int, list[dict]] = defaultdict(list)
        expected_samples = int(method["num_expected"])
        for artifact in method["seed_artifacts"]:
            seed = int(artifact["seed"])
            report_path = ROOT / artifact["report_json"]
            report = json.loads(report_path.read_text(encoding="utf-8"))
            for sample in report.get("logs", []):
                sample_index = int(sample["sample_index"])
                for point in sample.get("logs", []):
                    rows_by_iteration[int(point["iteration"])].append(
                        {
                            "seed": seed,
                            "sample_index": sample_index,
                            "runtime_sec": float(point["runtime_sec"]),
                            "operator_evaluations": float(point["operator_evaluations"]),
                            "phase_psnr_db": float(point["phase_psnr_db"]),
                        }
                    )

        if not rows_by_iteration:
            raise ValueError(f"No trajectory logs for {method_id}")

        summaries = []
        for iteration, rows in sorted(rows_by_iteration.items()):
            if len(rows) != expected_samples:
                raise ValueError(
                    f"Incomplete trajectory for {method_id} at iteration {iteration}: "
                    f"{len(rows)}/{expected_samples}"
                )
            image_psnr: dict[int, list[float]] = defaultdict(list)
            for row in rows:
                image_psnr[row["sample_index"]].append(row["phase_psnr_db"])
            cluster_means = np.asarray(
                [np.mean(values) for values in image_psnr.values()], dtype=float
            )
            if len(cluster_means) > 1:
                bootstrap_indices = rng.integers(
                    0,
                    len(cluster_means),
                    size=(bootstrap_replicates, len(cluster_means)),
                )
                bootstrap_means = cluster_means[bootstrap_indices].mean(axis=1)
                ci_low, ci_high = np.percentile(bootstrap_means, [2.5, 97.5])
            else:
                ci_low = ci_high = float(cluster_means[0])
            point_mean = float(np.mean([row["phase_psnr_db"] for row in rows]))
            summaries.append(
                {
                    "iteration": iteration,
                    "runtime_sec": float(np.mean([row["runtime_sec"] for row in rows])),
                    "operator_evaluations": float(
                        np.mean([row["operator_evaluations"] for row in rows])
                    ),
                    "phase_psnr_db": point_mean,
                    "ci95_low": float(ci_low),
                    "ci95_high": float(ci_high),
                    "ci95_halfwidth": float(max(point_mean - ci_low, ci_high - point_mean)),
                    "num_instances": len(rows),
                    "num_image_clusters": len(cluster_means),
                }
            )
        all_points[method_id] = summaries
    return all_points, payload["protocol"]


def write_csv(path: Path, points: dict[str, list[dict]]) -> None:
    fields = [
        "method_id",
        "method",
        "iteration",
        "runtime_sec",
        "operator_evaluations",
        "phase_psnr_db",
        "ci95_low",
        "ci95_high",
        "ci95_halfwidth",
        "num_instances",
        "num_image_clusters",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method_id, method_points in points.items():
            for point in method_points:
                writer.writerow(
                    {"method_id": method_id, "method": DISPLAY[method_id], **point}
                )


PANELS = [
    ("Classical/adapted solvers", ["twf_inspired", "raf_adapted", "robust_admm", "phasemax_style"]),
    ("Custom learned/unrolled", ["custom_unrolled_af", "fixed_mask_unrolled", "custom_unfolded_ap"]),
    ("Local diffusion attribution (20 images)", ["tuned_diffusion_raar_off", "tuned_diffusion_raar_on"]),
    ("DRUNet attribution (20 images)", ["red_cdp_prior_off", "red_cdp_prior_on"]),
]


def draw_method(ax, method_id: str, method_points: list[dict]) -> None:
    color, linestyle, marker = STYLES[method_id]
    x_key = getattr(ax, "_r3_x_key")
    x = np.asarray([point[x_key] for point in method_points])
    y = np.asarray([point["phase_psnr_db"] for point in method_points])
    ci_low = np.asarray([point["ci95_low"] for point in method_points])
    ci_high = np.asarray([point["ci95_high"] for point in method_points])
    markevery = max(1, len(x) // 5)
    ax.plot(
        x,
        y,
        color=color,
        linestyle=linestyle,
        linewidth=1.7,
        marker=marker,
        markersize=3.4,
        markevery=markevery,
        label=DISPLAY[method_id],
    )
    ax.fill_between(x, ci_low, ci_high, color=color, alpha=0.11, linewidth=0)


def plot_faceted_curve(
    points: dict[str, list[dict]],
    x_key: str,
    x_label: str,
    output_stem: Path,
    common_operator_budget: float | None = None,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.0), sharey=True)
    for ax, (title, method_ids) in zip(axes.flat, PANELS):
        ax._r3_x_key = x_key
        for method_id in method_ids:
            draw_method(ax, method_id, points[method_id])
        if common_operator_budget is not None:
            ax.axvline(
                common_operator_budget,
                color="black",
                linewidth=0.9,
                linestyle="-.",
            )
        ax.set_title(title, fontsize=10)
        ax.set_ylim(20.0, 34.0)
        ax.grid(True, which="both", alpha=0.22, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(loc="best", fontsize=7.1, frameon=False)

    classical_ax = axes.flat[0]
    inset = classical_ax.inset_axes([0.53, 0.08, 0.43, 0.27])
    inset._r3_x_key = x_key
    draw_method(inset, "null_pap", points["null_pap"])
    inset.set_ylim(4.76, 4.84)
    inset.tick_params(labelsize=6)
    inset.grid(True, alpha=0.18, linewidth=0.5)
    inset.set_title("Null-init PAP (separate scale)", fontsize=6.5)

    fig.supxlabel(x_label, fontsize=11)
    fig.supylabel("Phase-aligned PSNR (dB)", fontsize=11)
    if common_operator_budget is not None:
        fig.text(
            0.5,
            0.965,
            f"Dash-dot line: support-corrected common budget = {common_operator_budget:g}",
            ha="center",
            va="top",
            fontsize=8.5,
        )
    fig.tight_layout(rect=(0.035, 0.035, 1, 0.95))
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    points, protocol = load_points(args.results.resolve())
    write_csv(output_dir / "r3_curve_values.csv", points)
    plot_faceted_curve(
        points,
        "runtime_sec",
        "Initialization-inclusive wall-clock time (s)",
        output_dir / "r3_psnr_vs_time",
    )
    plot_faceted_curve(
        points,
        "operator_evaluations",
        r"Cumulative $A/A^H$ evaluations",
        output_dir / "r3_psnr_vs_operator_evals",
        float(protocol["table_common_operator_evals"]),
    )
    print(f"Generated curves for {len(points)} methods in {output_dir}")


if __name__ == "__main__":
    main()
