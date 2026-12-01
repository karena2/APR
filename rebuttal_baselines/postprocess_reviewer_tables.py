from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path(__file__).with_name("reviewer_postprocess_manifest.json")
DEFAULT_OUTPUT_DIR = ROOT_DIR / "rebuttal_baselines" / "postprocessed"
DEFAULT_TEX_PATH = ROOT_DIR / "files" / "Reviewer_Ready_Baseline_Values.generated.tex"

METRICS = (
    "phase_psnr_db",
    "measurement_residual",
    "runtime_sec",
    "iterations",
    "operator_evaluations",
    "prior_calls",
    "peak_memory_mb",
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}.")
    return value


def finite_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def percentile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot compute a percentile of an empty list.")
    position = probability * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def cluster_bootstrap_mean_ci(
    cluster_values: dict[int, list[float]],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any] | None:
    cluster_means = [
        mean(values)
        for _, values in sorted(cluster_values.items())
        if values
    ]
    if not cluster_means:
        return None
    point = mean(cluster_means)
    if len(cluster_means) == 1 or replicates < 2:
        return {
            "mean": point,
            "ci95_low": point,
            "ci95_high": point,
            "num_image_clusters": len(cluster_means),
            "bootstrap_replicates": max(0, replicates),
        }
    generator = random.Random(seed)
    size = len(cluster_means)
    bootstrapped = [
        mean(cluster_means[generator.randrange(size)] for _ in range(size))
        for _ in range(replicates)
    ]
    bootstrapped.sort()
    return {
        "mean": point,
        "ci95_low": percentile(bootstrapped, 0.025),
        "ci95_high": percentile(bootstrapped, 0.975),
        "num_image_clusters": size,
        "bootstrap_replicates": replicates,
    }


def descriptive(values: Iterable[float]) -> dict[str, Any] | None:
    collected = list(values)
    if not collected:
        return None
    return {
        "mean": mean(collected),
        "sd": stdev(collected) if len(collected) > 1 else 0.0,
        "n": len(collected),
    }


def expected_keys(protocol: dict[str, Any]) -> set[tuple[int, int]]:
    start = int(protocol["start_index"])
    count = int(protocol["num_samples_per_seed"])
    return {
        (int(seed), index)
        for seed in protocol["seeds"]
        for index in range(start, start + count)
    }


def protocol_with_override(
    protocol: dict[str, Any],
    override: dict[str, Any] | None,
) -> dict[str, Any]:
    return {**protocol, **(override or {})}


def normalize_row(
    raw: dict[str, Any],
    *,
    seed: int,
    source: Path,
    errors: list[str],
) -> dict[str, Any] | None:
    try:
        sample_index = int(raw["sample_index"])
    except (KeyError, TypeError, ValueError):
        errors.append(f"{source}: row has invalid sample_index={raw.get('sample_index')!r}")
        return None
    failure_type = str(raw.get("failure_type", "") or "").strip()
    psnr = finite_float(raw.get("phase_psnr_db"))
    if not failure_type and psnr is None:
        failure_type = "InvalidMetric"
    normalized = {
        **raw,
        "seed": seed,
        "sample_index": sample_index,
        "image_path": str(raw.get("image_path", "") or ""),
        "failure_type": failure_type,
        "failure_reason": str(raw.get("failure_reason", "") or ""),
        "success": not failure_type,
    }
    for metric in METRICS:
        normalized[metric] = finite_float(raw.get(metric))
    return normalized


def load_method(
    repo_root: Path,
    method_spec: dict[str, Any],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    rows: dict[tuple[int, int], dict[str, Any]] = {}
    logs: dict[tuple[int, int], list[dict[str, Any]]] = {}
    seed_artifacts: list[dict[str, Any]] = []
    start = int(protocol["start_index"])
    count = int(protocol["num_samples_per_seed"])
    expected_indices = set(range(start, start + count))

    for seed_value in protocol["seeds"]:
        seed = int(seed_value)
        relative_dir = Path(str(method_spec["path_template"]).format(seed=seed))
        run_dir = repo_root / relative_dir
        csv_path = run_dir / "per_sample.csv"
        report_path = run_dir / "report.json"
        artifact = {
            "seed": seed,
            "run_dir": relative_dir.as_posix(),
            "per_sample_csv": csv_path.relative_to(repo_root).as_posix(),
            "report_json": report_path.relative_to(repo_root).as_posix(),
        }
        seed_artifacts.append(artifact)
        if not csv_path.is_file():
            errors.append(f"missing per_sample.csv for seed {seed}: {csv_path}")
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))
        observed_indices: list[int] = []
        for raw in raw_rows:
            row = normalize_row(raw, seed=seed, source=csv_path, errors=errors)
            if row is None:
                continue
            key = (seed, int(row["sample_index"]))
            if key in rows:
                errors.append(f"duplicate row key {key} in {csv_path}")
                continue
            rows[key] = row
            observed_indices.append(key[1])
        if len(raw_rows) != count:
            errors.append(
                f"{csv_path}: observed {len(raw_rows)} rows, expected {count}"
            )
        if set(observed_indices) != expected_indices:
            missing = sorted(expected_indices.difference(observed_indices))
            extra = sorted(set(observed_indices).difference(expected_indices))
            errors.append(
                f"{csv_path}: index mismatch; missing={missing[:10]}, extra={extra[:10]}"
            )

        if not report_path.is_file():
            errors.append(f"missing report.json for seed {seed}: {report_path}")
            continue
        try:
            report = load_json(report_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"invalid report {report_path}: {exc}")
            continue
        report_rows = report.get("rows")
        if isinstance(report_rows, list) and len(report_rows) != count:
            errors.append(
                f"{report_path}: observed {len(report_rows)} report rows, expected {count}"
            )
        report_logs = report.get("logs")
        if not isinstance(report_logs, list):
            warnings.append(f"{report_path}: no trajectory logs")
            continue
        for sample_log in report_logs:
            if not isinstance(sample_log, dict):
                continue
            try:
                index = int(sample_log["sample_index"])
            except (KeyError, TypeError, ValueError):
                errors.append(f"{report_path}: trajectory has invalid sample_index")
                continue
            key = (seed, index)
            if key in logs:
                errors.append(f"{report_path}: duplicate trajectory key {key}")
                continue
            points = sample_log.get("logs", [])
            logs[key] = points if isinstance(points, list) else []

    expected = expected_keys(protocol)
    missing_keys = sorted(expected.difference(rows))
    extra_keys = sorted(set(rows).difference(expected))
    if missing_keys:
        errors.append(f"method is missing {len(missing_keys)} expected row keys")
    if extra_keys:
        errors.append(f"method has {len(extra_keys)} unexpected row keys")

    successful = [row for row in rows.values() if row["success"]]
    failures = [row for row in rows.values() if not row["success"]]
    summaries = {
        metric: descriptive(
            row[metric]
            for row in successful
            if row.get(metric) is not None
        )
        for metric in METRICS
    }

    psnr_clusters: dict[int, list[float]] = defaultdict(list)
    for row in successful:
        if row["phase_psnr_db"] is not None:
            psnr_clusters[int(row["sample_index"])].append(row["phase_psnr_db"])
    complete_psnr_clusters = {
        index: values
        for index, values in psnr_clusters.items()
        if len(values) == len(protocol["seeds"])
    }
    psnr_ci = cluster_bootstrap_mean_ci(
        complete_psnr_clusters,
        replicates=int(protocol["bootstrap_replicates"]),
        seed=int(protocol["bootstrap_seed"]),
    )

    return {
        "id": method_spec["id"],
        "name": method_spec["name"],
        "fidelity": method_spec.get("fidelity", ""),
        "r3": bool(method_spec.get("r3", False)),
        "complete": not errors,
        "errors": errors,
        "warnings": warnings,
        "seed_artifacts": seed_artifacts,
        "rows": rows,
        "logs": logs,
        "summary": summaries,
        "psnr_cluster_bootstrap_ci95": psnr_ci,
        "psnr_ci_complete_image_clusters": len(complete_psnr_clusters),
        "psnr_ci_incomplete_image_clusters": (
            int(protocol["num_samples_per_seed"]) - len(complete_psnr_clusters)
        ),
        "num_expected": len(expected),
        "num_observed": len(rows),
        "num_successes": len(successful),
        "num_failures": len(failures),
        "failure_rate": len(failures) / len(rows) if rows else None,
        "failure_types": dict(
            sorted(
                (
                    failure_type,
                    sum(
                        1
                        for row in failures
                        if row["failure_type"] == failure_type
                    ),
                )
                for failure_type in {row["failure_type"] for row in failures}
            )
        ),
    }


def paired_delta(
    off: dict[str, Any],
    on: dict[str, Any],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    expected = expected_keys(protocol)
    off_rows = off["rows"]
    on_rows = on["rows"]
    if set(off_rows) != set(on_rows):
        errors.append(
            f"row keys differ: off={len(off_rows)}, on={len(on_rows)}"
        )
    deltas_by_image: dict[int, list[float]] = defaultdict(list)
    usable_pairs = 0
    excluded_pairs = 0
    path_mismatches: list[tuple[int, int]] = []
    incomplete_images: list[int] = []
    seeds = {int(seed) for seed in protocol["seeds"]}

    for key in sorted(expected.intersection(off_rows).intersection(on_rows)):
        off_row = off_rows[key]
        on_row = on_rows[key]
        off_path = off_row["image_path"]
        on_path = on_row["image_path"]
        if off_path and on_path and off_path != on_path:
            path_mismatches.append(key)
            continue
        if (
            not off_row["success"]
            or not on_row["success"]
            or off_row["phase_psnr_db"] is None
            or on_row["phase_psnr_db"] is None
        ):
            excluded_pairs += 1
            continue
        deltas_by_image[key[1]].append(
            on_row["phase_psnr_db"] - off_row["phase_psnr_db"]
        )
        usable_pairs += 1
    if path_mismatches:
        errors.append(
            f"{len(path_mismatches)} paired image_path mismatches; "
            f"first={path_mismatches[:5]}"
        )

    complete_clusters = {
        index: values
        for index, values in deltas_by_image.items()
        if len(values) == len(seeds)
    }
    for index in range(
        int(protocol["start_index"]),
        int(protocol["start_index"]) + int(protocol["num_samples_per_seed"]),
    ):
        if index not in complete_clusters:
            incomplete_images.append(index)
    ci = cluster_bootstrap_mean_ci(
        complete_clusters,
        replicates=int(protocol["bootstrap_replicates"]),
        seed=int(protocol["bootstrap_seed"]),
    )
    all_clusters_complete = len(incomplete_images) == 0
    return {
        "complete": not errors and ci is not None,
        "all_image_clusters_complete": all_clusters_complete,
        "errors": errors,
        "usable_seed_image_pairs": usable_pairs,
        "excluded_seed_image_pairs": excluded_pairs,
        "complete_image_clusters": len(complete_clusters),
        "incomplete_image_clusters": len(incomplete_images),
        "incomplete_image_indices": incomplete_images,
        "delta_psnr_db": ci,
        "analysis": (
            "paired complete-image cluster bootstrap; each image is a cluster "
            "containing all measurement seeds"
        ),
        "missingness_warning": (
            ""
            if all_clusters_complete
            else (
                "CI is a complete-case analysis because one or more images had "
                "a failure in at least one seed or pair member."
            )
        ),
    }


def interpolate_trajectory(
    points: list[dict[str, Any]],
    *,
    x_field: str,
    target: float,
) -> float | None:
    valid: list[tuple[float, float]] = []
    for point in points:
        if not isinstance(point, dict):
            continue
        x = finite_float(point.get(x_field))
        y = finite_float(point.get("phase_psnr_db"))
        if x is not None and y is not None:
            valid.append((x, y))
    if not valid:
        return None
    valid.sort()
    collapsed: list[tuple[float, float]] = []
    for x, y in valid:
        if collapsed and x == collapsed[-1][0]:
            collapsed[-1] = (x, y)
        else:
            collapsed.append((x, y))
    if target < collapsed[0][0] or target > collapsed[-1][0]:
        return None
    for x, y in collapsed:
        if x == target:
            return y
    for (x0, y0), (x1, y1) in zip(collapsed, collapsed[1:]):
        if x0 < target < x1:
            weight = (target - x0) / (x1 - x0)
            return y0 * (1.0 - weight) + y1 * weight
    return None


def trajectory_grid(
    method: dict[str, Any],
    protocol: dict[str, Any],
    *,
    x_field: str,
    targets: list[float],
) -> list[dict[str, Any]]:
    expected_count = len(expected_keys(protocol))
    results = []
    for target in targets:
        values = [
            interpolated
            for points in method["logs"].values()
            if (
                interpolated := interpolate_trajectory(
                    points,
                    x_field=x_field,
                    target=float(target),
                )
            )
            is not None
        ]
        summary = descriptive(values)
        results.append(
            {
                "budget": target,
                "phase_psnr_db": summary,
                "coverage": len(values),
                "expected": expected_count,
                "coverage_fraction": len(values) / expected_count,
                "table_eligible": len(values) == expected_count,
            }
        )
    return results


def find_grid_point(
    grid: list[dict[str, Any]],
    target: float,
) -> dict[str, Any] | None:
    return next(
        (
            point
            for point in grid
            if math.isclose(float(point["budget"]), target, rel_tol=0.0, abs_tol=1e-12)
        ),
        None,
    )


def format_mean_sd(
    summary: dict[str, Any] | None,
    *,
    digits: int = 2,
) -> str:
    if summary is None:
        return "PENDING"
    return f"{summary['mean']:.{digits}f} ± {summary['sd']:.{digits}f}"


def format_scalar_summary(
    summary: dict[str, Any] | None,
    *,
    digits: int = 2,
    constant_integer: bool = False,
) -> str:
    if summary is None:
        return "PENDING"
    if constant_integer and summary["sd"] == 0.0:
        return str(int(round(summary["mean"])))
    return format_mean_sd(summary, digits=digits)


def latex_text(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in value)


def latex_value(value: str) -> str:
    if value == "PENDING":
        return r"\textit{PENDING}"
    return latex_text(value).replace(" ± ", r"$\pm$")


def r3_record(
    method: dict[str, Any],
    protocol: dict[str, Any],
    time_grid: list[dict[str, Any]],
    operator_grid: list[dict[str, Any]],
) -> dict[str, Any]:
    table_time = find_grid_point(time_grid, float(protocol["table_common_time_sec"]))
    table_operator = find_grid_point(
        operator_grid,
        float(protocol["table_common_operator_evals"]),
    )

    def eligible_value(point: dict[str, Any] | None) -> str:
        if method["num_observed"] == 0:
            return "PENDING"
        if point is None or not point["table_eligible"]:
            coverage = 0 if point is None else point["coverage"]
            return f"N/A ({coverage}/{method['num_expected']})"
        return format_mean_sd(point["phase_psnr_db"])

    failure_text = (
        "PENDING"
        if method["num_observed"] == 0
        else (
            f"{method['num_failures']}/{method['num_observed']} "
            f"({100.0 * method['failure_rate']:.2f}%)"
        )
    )
    return {
        "id": method["id"],
        "method": method["name"],
        "complete": method["complete"],
        "psnr_db_mean_sd": format_mean_sd(method["summary"]["phase_psnr_db"]),
        "time_sec_mean_sd": format_mean_sd(
            method["summary"]["runtime_sec"],
            digits=3,
        ),
        "iterations_layers": format_scalar_summary(
            method["summary"]["iterations"],
            constant_integer=True,
        ),
        "operator_evaluations": format_scalar_summary(
            method["summary"]["operator_evaluations"],
            constant_integer=True,
        ),
        "prior_calls": format_scalar_summary(
            method["summary"]["prior_calls"],
            constant_integer=True,
        ),
        "peak_memory_mb": format_mean_sd(
            method["summary"]["peak_memory_mb"],
            digits=1,
        ),
        "failures": failure_text,
        "psnr_at_common_time": eligible_value(table_time),
        "common_time_sec": protocol["table_common_time_sec"],
        "psnr_at_common_operator_evals": eligible_value(table_operator),
        "common_operator_evals": protocol["table_common_operator_evals"],
        "fidelity": method["fidelity"],
    }


def format_paired_delta(result: dict[str, Any] | None) -> str:
    if result is None:
        return "Reference within pair"
    ci = result.get("delta_psnr_db")
    if ci is None:
        return "PENDING"
    formatted = (
        f"{ci['mean']:+.2f} dB "
        f"[{ci['ci95_low']:+.2f}, {ci['ci95_high']:+.2f}]"
    )
    if not result.get("all_image_clusters_complete", False):
        total = (
            int(result.get("complete_image_clusters", 0))
            + int(result.get("incomplete_image_clusters", 0))
        )
        formatted += (
            f"; n={result.get('complete_image_clusters', 0)}/{total} images"
        )
    return formatted


def r2_record(
    method: dict[str, Any],
    method_spec: dict[str, Any],
    *,
    paired_result: dict[str, Any] | None,
    prior_strength: float | None,
) -> dict[str, Any]:
    failure_text = (
        "PENDING"
        if method["num_observed"] == 0
        else (
            f"{method['num_failures']}/{method['num_observed']} "
            f"({100.0 * method['failure_rate']:.2f}%)"
        )
    )
    selected_setting = str(method_spec.get("r2_selected_setting", ""))
    selected_setting = selected_setting.replace(
        "{prior_strength}",
        "PENDING" if prior_strength is None else f"{prior_strength:g}",
    )
    return {
        "id": method["id"],
        "method": str(method_spec.get("r2_name", method["name"])),
        "prior": str(method_spec.get("r2_prior", "PENDING")),
        "selected_prior_setting": selected_setting or "PENDING",
        "psnr_db_mean_sd": format_mean_sd(method["summary"]["phase_psnr_db"]),
        "paired_delta_on_off_ci95": format_paired_delta(paired_result),
        "measurement_residual_mean_sd": format_mean_sd(
            method["summary"]["measurement_residual"],
            digits=4,
        ),
        "prior_calls": format_scalar_summary(
            method["summary"]["prior_calls"],
            constant_integer=True,
        ),
        "time_sec_mean_sd": format_mean_sd(
            method["summary"]["runtime_sec"],
            digits=3,
        ),
        "failures": failure_text,
    }


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0]) if records else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def write_latex(
    path: Path,
    r2_records: list[dict[str, Any]],
    r3_records: list[dict[str, Any]],
    protocol: dict[str, Any],
) -> None:
    lines = [
        "% AUTO-GENERATED by postprocess_reviewer_tables.py.",
        "% Do not treat PENDING or N/A cells as numerical results.",
        (
            f"% Common table budgets: {protocol['table_common_time_sec']} s and "
            f"{protocol['table_common_operator_evals']} A/A^H evaluations."
        ),
        "",
        (
            "% R2 rows in the exact column order: method & prior & selected setting "
            "& PSNR & paired delta & residual & prior calls & time & failures"
        ),
    ]
    for record in r2_records:
        lines.append(
            " & ".join(
                [
                    latex_text(record["method"]),
                    latex_value(record["prior"]),
                    latex_value(record["selected_prior_setting"]),
                    latex_value(record["psnr_db_mean_sd"]),
                    latex_value(record["paired_delta_on_off_ci95"]),
                    latex_value(record["measurement_residual_mean_sd"]),
                    latex_value(record["prior_calls"]),
                    latex_value(record["time_sec_mean_sd"]),
                    latex_value(record["failures"]),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            "",
            "% R3 baseline rows in the exact numerical-column order of Table R3.",
        ]
    )
    for record in r3_records:
        lines.append(
            " & ".join(
                [
                    latex_text(record["method"]),
                    latex_value(record["psnr_db_mean_sd"]),
                    latex_value(record["time_sec_mean_sd"]),
                    latex_value(record["iterations_layers"]),
                    latex_value(record["operator_evaluations"]),
                    latex_value(record["prior_calls"]),
                    latex_value(record["peak_memory_mb"]),
                    latex_value(record["failures"]),
                    latex_value(record["psnr_at_common_time"]),
                    latex_value(record["psnr_at_common_operator_evals"]),
                    latex_text(record["fidelity"]),
                ]
            )
            + r" \\"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def serializable_method(method: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in method.items()
        if key not in {"rows", "logs"}
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate paired baseline holdout artifacts into reviewer-ready "
            "R2/R3 values without executing experiments."
        )
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--repo-root", type=Path, default=ROOT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tex-output", type=Path, default=DEFAULT_TEX_PATH)
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Exit nonzero unless every non-gray baseline artifact is complete.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    repo_root = args.repo_root.resolve()
    manifest_path = args.manifest.resolve()
    manifest = load_json(manifest_path)
    protocol = manifest["protocol"]
    method_protocols = {
        spec["id"]: protocol_with_override(
            protocol,
            spec.get("protocol_override"),
        )
        for spec in manifest["methods"]
    }
    methods = {
        spec["id"]: load_method(
            repo_root,
            spec,
            method_protocols[spec["id"]],
        )
        for spec in manifest["methods"]
    }

    trajectories: dict[str, Any] = {}
    r3_records: list[dict[str, Any]] = []
    for spec in manifest["methods"]:
        method = methods[spec["id"]]
        method_protocol = method_protocols[spec["id"]]
        time_grid = trajectory_grid(
            method,
            method_protocol,
            x_field="runtime_sec",
            targets=[float(value) for value in protocol["time_grid_sec"]],
        )
        operator_grid = trajectory_grid(
            method,
            method_protocol,
            x_field="operator_evaluations",
            targets=[float(value) for value in protocol["operator_grid"]],
        )
        trajectories[method["id"]] = {
            "time_sec": time_grid,
            "operator_evaluations": operator_grid,
        }
        if method["r3"]:
            r3_records.append(
                r3_record(method, method_protocol, time_grid, operator_grid)
            )

    pair_results: list[dict[str, Any]] = []
    r2_ids: list[str] = []
    for pair_spec in manifest["r2_pairs"]:
        off_id = pair_spec["off_method"]
        on_id = pair_spec["on_method"]
        r2_ids.extend([off_id, on_id])
        pair_results.append(
            {
                **pair_spec,
                "result": paired_delta(
                    methods[off_id],
                    methods[on_id],
                    protocol_with_override(
                        protocol,
                        pair_spec.get("protocol_override"),
                    ),
                ),
            }
        )
    selection_files = manifest.get("selection_files", {})
    prior_strength: float | None = None
    red_selection_value = selection_files.get("red_cdp")
    if red_selection_value:
        red_selection_path = repo_root / str(red_selection_value)
        if red_selection_path.is_file():
            try:
                red_selection = load_json(red_selection_path)
                prior_strength = finite_float(
                    red_selection.get("winners", {})
                    .get("red_cdp", {})
                    .get("prior_strength")
                )
            except (OSError, ValueError, json.JSONDecodeError):
                prior_strength = None
    method_specs = {spec["id"]: spec for spec in manifest["methods"]}
    pair_by_on = {
        pair["on_method"]: pair["result"]
        for pair in pair_results
    }
    r2_records = [
        r2_record(
            methods[method_id],
            method_specs[method_id],
            paired_result=pair_by_on.get(method_id),
            prior_strength=prior_strength,
        )
        for method_id in dict.fromkeys(r2_ids)
    ]

    required_method_ids = {
        spec["id"]
        for spec in manifest["methods"]
        if bool(spec.get("r3", False))
    }.union(r2_ids)
    all_methods_complete = all(
        methods[method_id]["complete"] for method_id in required_method_ids
    )
    all_pairs_complete = all(pair["result"]["complete"] for pair in pair_results)
    r2_values_complete = all(
        all(
            "PENDING" not in str(value)
            for key, value in record.items()
            if key not in {"id", "method"}
        )
        for record in r2_records
    )
    justified_na_keys = set()
    if protocol.get("common_time_policy") == "report_na_no_all_instance_support_intersection":
        justified_na_keys.add("psnr_at_common_time")
    r3_values_complete = all(
        all(
            "PENDING" not in str(value)
            and (key in justified_na_keys or not str(value).startswith("N/A"))
            for key, value in record.items()
            if key not in {"id", "method", "complete", "fidelity"}
        )
        for record in r3_records
    )
    complete = (
        all_methods_complete
        and all_pairs_complete
        and r2_values_complete
        and r3_values_complete
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    full_report = {
        "schema_version": 1,
        "manifest": manifest_path.relative_to(repo_root).as_posix(),
        "protocol": protocol,
        "complete": complete,
        "methods_complete": all_methods_complete,
        "pairs_complete": all_pairs_complete,
        "r2_numerical_cells_complete": r2_values_complete,
        "r3_numerical_cells_complete": r3_values_complete,
        "statistical_unit": {
            "descriptive_mean_sd": "all successful seed-image instances pooled",
            "confidence_intervals": (
                "paired image-cluster bootstrap; all seeds retained within each image"
            ),
            "failure_handling": (
                "failures reported in the denominator and excluded from numerical "
                "means; paired CI uses only images complete for every seed in both rows"
            ),
        },
        "methods": {
            method_id: serializable_method(method)
            for method_id, method in methods.items()
        },
        "r2_pairs": pair_results,
        "r2_records": r2_records,
        "r3_records": r3_records,
        "trajectories": trajectories,
        "external_reference_rows_not_processed": manifest.get(
            "external_reference_rows",
            [],
        ),
    }
    (output_dir / "reviewer_ready_results.json").write_text(
        json.dumps(full_report, indent=2) + "\n",
        encoding="utf-8",
    )
    write_csv(output_dir / "r2_baseline_values.csv", r2_records)
    write_csv(output_dir / "r3_baseline_values.csv", r3_records)
    (output_dir / "trajectory_values.json").write_text(
        json.dumps(trajectories, indent=2) + "\n",
        encoding="utf-8",
    )
    write_latex(
        args.tex_output.resolve(),
        r2_records,
        r3_records,
        protocol,
    )

    print(
        f"Reviewer-ready postprocessor: complete={complete}; "
        f"methods={sum(methods[mid]['complete'] for mid in required_method_ids)}/"
        f"{len(required_method_ids)}; "
        f"pairs={sum(pair['result']['complete'] for pair in pair_results)}/"
        f"{len(pair_results)}"
    )
    for method_id in sorted(required_method_ids):
        method = methods[method_id]
        state = "PASS" if method["complete"] else "PENDING"
        print(
            f"[{state}] {method_id}: observed={method['num_observed']}/"
            f"{method['num_expected']}, failures={method['num_failures']}"
        )
        for error in method["errors"]:
            print(f"  ERROR: {error}")
    print(f"JSON: {output_dir / 'reviewer_ready_results.json'}")
    print(f"R2 CSV: {output_dir / 'r2_baseline_values.csv'}")
    print(f"R3 CSV: {output_dir / 'r3_baseline_values.csv'}")
    print(f"LaTeX rows: {args.tex_output.resolve()}")

    if args.require_complete and not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
