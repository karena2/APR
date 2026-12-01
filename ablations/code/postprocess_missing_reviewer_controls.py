#!/usr/bin/env python3
"""Aggregate paired APR component/open-loop controls from raw image results."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path


EXPERIMENTS = {
    "A0_full_B12_reference": "Full APR, 30 epochs",
    "A0_full_10epoch_reference": "Full APR, 10 epochs",
    "A1_fixed_solver_unrolled_raf": "Fixed unrolled-RAF solver",
    "A2_fixed_likelihood_amplitude": "Fixed amplitude likelihood",
    "A3_fixed_prior_drunet": "Fixed DRUNet prior",
    "A4_fixed_hyperparameters": "Fixed hyperparameters",
    "A9_learned_open_loop_schedule": "Learned open-loop schedule",
}


def read_rows(path: Path, expected: int) -> dict[int, dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        raw = list(csv.DictReader(handle))
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} rows in {path}, found {len(raw)}")
    rows: dict[int, dict[str, object]] = {}
    for row in raw:
        index = int(row["sample_index"])
        psnr = float(row["phase_psnr_db"])
        if not (-1000.0 < psnr < 1000.0):
            raise ValueError(f"Invalid PSNR for sample {index} in {path}: {psnr}")
        rows[index] = {
            "image_path": row["image_path"],
            "phase_psnr_db": psnr,
        }
    if len(rows) != expected:
        raise ValueError(f"Duplicate sample indices in {path}")
    return rows


def bootstrap_ci(deltas: list[float], draws: int = 10000) -> tuple[float, float]:
    rng = random.Random(202604)
    estimates = []
    for _ in range(draws):
        estimates.append(statistics.mean(rng.choice(deltas) for _ in deltas))
    estimates.sort()
    return estimates[int(0.025 * draws)], estimates[min(draws - 1, int(0.975 * draws))]


def summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("ablations/postprocessed"))
    parser.add_argument("--expected-images", type=int, default=500)
    args = parser.parse_args()

    rows_by_experiment: dict[str, dict[int, dict[str, object]]] = {}
    for experiment in EXPERIMENTS:
        run_dir = args.input_root / experiment / "evaluation_600"
        report_path = run_dir / "report.json"
        if not report_path.exists():
            raise FileNotFoundError(report_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if int(report["dataset"]["num_selected_images"]) != args.expected_images:
            raise ValueError(f"Incomplete report: {report_path}")
        if int(report["config"]["max_iters"]) != 600:
            raise ValueError(f"Non-600-step report: {report_path}")
        if int(report["config"]["seed"]) != 0 or int(report["config"]["num_masks"]) != 1:
            raise ValueError(f"Seed/mask protocol mismatch: {report_path}")
        agent = report["agent"]
        agent_config = agent["config"]
        if agent.get("action_seed") != 0:
            raise ValueError(f"Action-seed protocol mismatch: {report_path}")
        if experiment == "A1_fixed_solver_unrolled_raf" and agent["solver_portfolio"] != ["unrolled_raf"]:
            raise ValueError(f"A1 solver mismatch: {report_path}")
        if experiment == "A2_fixed_likelihood_amplitude" and agent["likelihood_portfolio"] != ["amplitude"]:
            raise ValueError(f"A2 likelihood mismatch: {report_path}")
        if experiment == "A3_fixed_prior_drunet" and agent["prior_portfolio"] != ["drunet_legacy"]:
            raise ValueError(f"A3 prior mismatch: {report_path}")
        if bool(agent_config.get("fixed_continuous_actions")) != (experiment == "A4_fixed_hyperparameters"):
            raise ValueError(f"Fixed-continuous protocol mismatch: {report_path}")
        if bool(agent_config.get("open_loop_schedule")) != (experiment == "A9_learned_open_loop_schedule"):
            raise ValueError(f"Open-loop protocol mismatch: {report_path}")
        rows_by_experiment[experiment] = read_rows(run_dir / "per_sample.csv", args.expected_images)

    reference_keys = set(rows_by_experiment["A0_full_B12_reference"])
    if reference_keys != set(range(args.expected_images)):
        raise ValueError("Reference run is not validation[0:expected_images].")
    reference_paths = {
        key: row["image_path"] for key, row in rows_by_experiment["A0_full_B12_reference"].items()
    }
    for experiment, rows in rows_by_experiment.items():
        if set(rows) != reference_keys:
            raise ValueError(f"Sample-index mismatch for {experiment}")
        if any(rows[key]["image_path"] != reference_paths[key] for key in reference_keys):
            raise ValueError(f"Image-path mismatch for {experiment}")

    result: dict[str, object] = {
        "protocol": {
            "evaluation_images": args.expected_images,
            "training_measurement_action_seed": 0,
            "iterations": 600,
            "uncertainty": "image-level SD and paired image bootstrap CI; no training-seed uncertainty",
        },
        "experiments": {},
        "paired_effects": {},
    }
    for experiment, label in EXPERIMENTS.items():
        values = [float(rows_by_experiment[experiment][key]["phase_psnr_db"]) for key in sorted(reference_keys)]
        result["experiments"][experiment] = {"label": label, **summary(values)}

    comparisons = {
        "A1_fixed_solver_unrolled_raf": "A0_full_B12_reference",
        "A2_fixed_likelihood_amplitude": "A0_full_B12_reference",
        "A3_fixed_prior_drunet": "A0_full_B12_reference",
        "A4_fixed_hyperparameters": "A0_full_B12_reference",
        "A9_learned_open_loop_schedule": "A0_full_10epoch_reference",
    }
    for experiment, reference in comparisons.items():
        deltas = [
            float(rows_by_experiment[experiment][key]["phase_psnr_db"])
            - float(rows_by_experiment[reference][key]["phase_psnr_db"])
            for key in sorted(reference_keys)
        ]
        low, high = bootstrap_ci(deltas)
        result["paired_effects"][experiment] = {
            "reference": reference,
            "mean_delta_db": statistics.mean(deltas),
            "ci95_paired_image_bootstrap": [low, high],
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "missing_reviewer_controls.json"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    lines = ["| Control | PSNR (dB) | Paired effect (95% CI) |", "|---|---:|---:|"]
    for experiment, label in EXPERIMENTS.items():
        stats = result["experiments"][experiment]
        effect = result["paired_effects"].get(experiment)
        effect_text = "Reference"
        if effect is not None:
            effect_text = (
                f"{effect['mean_delta_db']:+.3f} "
                f"[{effect['ci95_paired_image_bootstrap'][0]:+.3f}, "
                f"{effect['ci95_paired_image_bootstrap'][1]:+.3f}]"
            )
        lines.append(f"| {label} | {stats['mean']:.3f} ± {stats['sd']:.3f} | {effect_text} |")
    lines.extend(
        [
            "",
            "A1--A4 are paired against Full APR (30 epochs). The learned open-loop schedule is paired against Full APR (10 epochs).",
            "Uncertainty is across the 500 paired images under seed 0; it does not include independent training-seed variation.",
        ]
    )
    md_path = args.output_dir / "missing_reviewer_controls.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
