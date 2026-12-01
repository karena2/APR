#!/usr/bin/env python3
"""Strictly aggregate the paired Full-APR / learned-prior-disabled R3 runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path


SEEDS = (101, 202, 303)
VARIANTS = {
    "apr_without_learned_prior": "APR with DRUNet disabled at inference",
    "full": "Full APR (30-epoch checkpoint)",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sample_sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def fmt(values: list[float], digits: int = 2) -> str:
    return f"{statistics.mean(values):.{digits}f} ± {sample_sd(values):.{digits}f}"


def interpolate_at_budget(
    init_calls: float,
    init_psnr: float,
    actions: list[dict[str, str]],
    budget: float,
) -> float | None:
    points = [(init_calls, init_psnr)]
    points.extend(
        (float(row["operator_evaluations"]), float(row["psnr"]))
        for row in actions
        if row.get("operator_evaluations") not in (None, "")
    )
    points.sort(key=lambda item: item[0])
    if not points or budget < points[0][0] or budget > points[-1][0]:
        return None
    for left, right in zip(points, points[1:]):
        if left[0] == budget:
            return left[1]
        if left[0] <= budget <= right[0]:
            if right[0] == left[0]:
                return right[1]
            weight = (budget - left[0]) / (right[0] - left[0])
            return left[1] + weight * (right[1] - left[1])
    return points[-1][1] if points[-1][0] == budget else None


def clustered_bootstrap_ci(paired: dict[tuple[int, int], float], draws: int = 10000) -> tuple[float, float]:
    by_image: dict[int, list[float]] = defaultdict(list)
    for (_, sample_index), value in paired.items():
        by_image[sample_index].append(value)
    image_ids = sorted(by_image)
    rng = random.Random(202604)
    estimates = []
    for _ in range(draws):
        selected = [rng.choice(image_ids) for _ in image_ids]
        values = [value for image_id in selected for value in by_image[image_id]]
        estimates.append(statistics.mean(values))
    estimates.sort()
    return estimates[int(0.025 * draws)], estimates[min(draws - 1, int(0.975 * draws))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("runs/rebuttal_baselines/apr_r3"))
    parser.add_argument("--output-dir", type=Path, default=Path("rebuttal_baselines/postprocessed"))
    parser.add_argument("--expected-images", type=int, default=50)
    parser.add_argument("--common-operator-evals", type=float, default=410.0)
    args = parser.parse_args()

    all_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    keyed: dict[str, dict[tuple[int, int], dict[str, object]]] = defaultdict(dict)
    for variant in VARIANTS:
        for seed in SEEDS:
            run_dir = args.input_root / variant / f"seed_{seed}"
            report_path = run_dir / "report.json"
            if not report_path.exists():
                raise FileNotFoundError(f"Missing completed run: {report_path}")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            disabled = report.get("agent", {}).get("disabled_priors_at_evaluation", [])
            expected_disabled = ["drunet_legacy"] if variant == "apr_without_learned_prior" else []
            if disabled != expected_disabled:
                raise ValueError(f"Intervention mismatch in {report_path}: {disabled}")
            rows = read_csv(run_dir / "per_sample.csv")
            actions = read_csv(run_dir / "action_trace.csv")
            if len(rows) != args.expected_images:
                raise ValueError(f"Expected {args.expected_images} rows in {run_dir}, found {len(rows)}")
            actions_by_sample: dict[int, list[dict[str, str]]] = defaultdict(list)
            for action in actions:
                actions_by_sample[int(action["sample_index"])].append(action)
            for row in rows:
                sample_index = int(row["sample_index"])
                sample_actions = actions_by_sample[sample_index]
                if len(sample_actions) != int(row["iterations"]):
                    raise ValueError(
                        f"Incomplete trajectory for {variant}, seed={seed}, sample={sample_index}: "
                        f"{len(sample_actions)} actions"
                    )
                matched = interpolate_at_budget(
                    float(row["init_operator_evaluations"]),
                    float(row["init_phase_psnr_db"]),
                    sample_actions,
                    args.common_operator_evals,
                )
                parsed: dict[str, object] = {
                    "seed": seed,
                    "sample_index": sample_index,
                    "phase_psnr_db": float(row["phase_psnr_db"]),
                    "runtime_sec": float(row["runtime_sec"]),
                    "iterations": int(row["iterations"]),
                    "operator_evaluations": int(row["operator_evaluations"]),
                    "prior_calls": int(row["prior_calls"]),
                    "peak_memory_mb": float(row["peak_memory_mb"]),
                    "psnr_at_common_operator_evals": matched,
                }
                all_rows[variant].append(parsed)
                keyed[variant][(seed, sample_index)] = parsed

    if set(keyed["full"]) != set(keyed["apr_without_learned_prior"]):
        raise ValueError("Full APR and learned-prior-disabled runs are not exactly paired.")

    result: dict[str, object] = {
        "protocol": {
            "seeds": list(SEEDS),
            "images_per_seed": args.expected_images,
            "common_operator_evals": args.common_operator_evals,
            "ablation": (
                "The frozen 30-epoch controller is retained; policy-selected drunet_legacy actions "
                "are replaced by none at inference. This is an intervention, not a retrained policy."
            ),
        },
        "rows": {},
    }
    for variant, label in VARIANTS.items():
        rows = all_rows[variant]
        matched = [float(row["psnr_at_common_operator_evals"]) for row in rows if row["psnr_at_common_operator_evals"] is not None]
        if len(matched) != len(rows):
            raise ValueError(
                f"Budget {args.common_operator_evals:g} is not bracketed by all {variant} trajectories "
                f"({len(matched)}/{len(rows)} admissible)."
            )
        result["rows"][variant] = {
            "label": label,
            "n": len(rows),
            "phase_psnr_db": fmt([float(row["phase_psnr_db"]) for row in rows]),
            "runtime_sec": fmt([float(row["runtime_sec"]) for row in rows], 3),
            "iterations": fmt([float(row["iterations"]) for row in rows], 1),
            "operator_evaluations": fmt([float(row["operator_evaluations"]) for row in rows], 1),
            "learned_prior_calls": fmt([float(row["prior_calls"]) for row in rows], 1),
            "peak_memory_mb": fmt([float(row["peak_memory_mb"]) for row in rows], 1),
            "psnr_at_common_operator_evals": fmt(matched),
        }

    paired_delta = {
        key: float(keyed["full"][key]["phase_psnr_db"])
        - float(keyed["apr_without_learned_prior"][key]["phase_psnr_db"])
        for key in keyed["full"]
    }
    ci_low, ci_high = clustered_bootstrap_ci(paired_delta)
    result["paired_full_minus_disabled_psnr_db"] = {
        "mean": statistics.mean(paired_delta.values()),
        "ci95_image_cluster_bootstrap": [ci_low, ci_high],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "r3_apr_values.json"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        f"| Method | Final PSNR | Time (s) | Calls | PSNR at {args.common_operator_evals:g} calls |",
        "|---|---:|---:|---:|---:|",
    ]
    for variant in ("apr_without_learned_prior", "full"):
        row = result["rows"][variant]
        md_lines.append(
            f"| {row['label']} | {row['phase_psnr_db']} | {row['runtime_sec']} | "
            f"{row['operator_evaluations']} | {row['psnr_at_common_operator_evals']} |"
        )
    delta = result["paired_full_minus_disabled_psnr_db"]
    md_lines.extend(
        [
            "",
            f"Paired Full-minus-disabled PSNR: {delta['mean']:.3f} dB "
            f"(95% image-cluster bootstrap CI [{delta['ci95_image_cluster_bootstrap'][0]:.3f}, "
            f"{delta['ci95_image_cluster_bootstrap'][1]:.3f}]).",
            "",
            "The ablation disables DRUNet actions in the frozen 30-epoch APR policy at inference; it is not a retrained policy.",
        ]
    )
    md_path = args.output_dir / "r3_apr_values.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(md_path)
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
