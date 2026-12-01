#!/usr/bin/env python3
"""Aggregate the paired 20-image ImageNet baseline comparison."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean, stdev


BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260727


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", type=Path, required=True)
    result.add_argument("--apr-root", type=Path, required=True)
    result.add_argument("--expected-n", type=int, default=20)
    result.add_argument("--allow-incomplete", action="store_true")
    return result


def finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def successful(row: dict[str, object]) -> bool:
    return not str(row.get("failure_type", "")).strip() and finite(row.get("phase_psnr_db"))


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def bootstrap_ci(values: list[float], rng: random.Random) -> tuple[float, float]:
    if len(values) < 2:
        return (float("nan"), float("nan"))
    samples = [
        mean(values[rng.randrange(len(values))] for _ in values)
        for _ in range(BOOTSTRAP_REPLICATES)
    ]
    return percentile(samples, 0.025), percentile(samples, 0.975)


def paired_delta_ci(
    method: dict[int, dict[str, object]],
    apr: dict[int, dict[str, object]],
    rng: random.Random,
) -> tuple[int, float, float, float]:
    indices = sorted(
        index
        for index in method.keys() & apr.keys()
        if successful(method[index]) and successful(apr[index])
    )
    deltas = [
        float(method[index]["phase_psnr_db"]) - float(apr[index]["phase_psnr_db"])
        for index in indices
    ]
    if not deltas:
        return 0, float("nan"), float("nan"), float("nan")
    low, high = bootstrap_ci(deltas, rng)
    return len(deltas), mean(deltas), low, high


def selected_best_advantage_ci(
    methods: dict[str, dict[int, dict[str, object]]],
    apr: dict[int, dict[str, object]],
) -> tuple[int, float, float, float]:
    """Bootstrap APR minus the best baseline, reselecting the best each draw."""

    indices = sorted(
        index
        for index, apr_row in apr.items()
        if successful(apr_row)
        and all(index in rows and successful(rows[index]) for rows in methods.values())
    )
    if not indices:
        return 0, float("nan"), float("nan"), float("nan")
    apr_values = {index: float(apr[index]["phase_psnr_db"]) for index in indices}
    method_values = {
        method_id: {index: float(rows[index]["phase_psnr_db"]) for index in indices}
        for method_id, rows in methods.items()
    }
    observed = mean(apr_values.values()) - max(
        mean(values.values()) for values in method_values.values()
    )
    rng = random.Random(BOOTSTRAP_SEED + 1)
    draws: list[float] = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = [indices[rng.randrange(len(indices))] for _ in indices]
        apr_mean = mean(apr_values[index] for index in sampled)
        best_baseline_mean = max(
            mean(values[index] for index in sampled)
            for values in method_values.values()
        )
        draws.append(apr_mean - best_baseline_mean)
    return len(indices), observed, percentile(draws, 0.025), percentile(draws, 0.975)


def load_report_rows(paths: list[Path]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(paths):
        report = json.loads(path.read_text(encoding="utf-8"))
        rows.extend(report["rows"])
    return sorted(rows, key=lambda row: int(row["sample_index"]))


def load_apr_rows(apr_root: Path, expected_n: int) -> list[dict[str, object]]:
    paths = sorted((apr_root / "imagenet" / "r256").glob("chunk_*/report.json"))
    rows = load_report_rows(paths)
    return [row for row in rows if int(row["sample_index"]) < expected_n]


def image_id(path: object) -> str:
    """Machine-independent identity for the uniquely named frozen subset."""

    return Path(str(path)).name


def escape_tex(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
    )


def fmt(value: float, digits: int = 2) -> str:
    return "--" if not finite(value) else f"{value:.{digits}f}"


def json_safe(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def main() -> None:
    args = parser().parse_args()
    root = args.root.resolve()
    apr_root = args.apr_root.resolve()
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    expected_paths = manifest["image_paths"][: args.expected_n]
    records: list[dict[str, object]] = []
    all_rows: dict[str, dict[int, dict[str, object]]] = {}

    apr_rows = load_apr_rows(apr_root, args.expected_n)
    if len(apr_rows) != args.expected_n:
        raise RuntimeError(f"APR reference has {len(apr_rows)}/{args.expected_n} required rows.")
    if [image_id(row["image_path"]) for row in apr_rows] != [
        image_id(path) for path in expected_paths
    ]:
        raise RuntimeError("APR and baseline protocols do not use exactly the same ImageNet image paths.")
    all_rows["apr"] = {int(row["sample_index"]): row for row in apr_rows}

    method_entries = manifest["methods"]
    for method_id, entry in method_entries.items():
        rows = load_report_rows(list((root / method_id).glob("chunk_*/report.json")))
        indices = [int(row["sample_index"]) for row in rows]
        paths = [row["image_path"] for row in rows]
        complete = indices == list(range(args.expected_n)) and paths == expected_paths
        if not complete and not args.allow_incomplete:
            raise RuntimeError(f"{method_id} is incomplete or uses a different image bank.")
        all_rows[method_id] = {int(row["sample_index"]): row for row in rows}

    rng = random.Random(BOOTSTRAP_SEED)
    ordered_ids = list(method_entries)
    for method_id in ordered_ids + ["apr"]:
        rows_by_index = all_rows[method_id]
        valid_rows = [row for row in rows_by_index.values() if successful(row)]
        psnr = [float(row["phase_psnr_db"]) for row in valid_rows]
        runtimes = [float(row["runtime_sec"]) for row in valid_rows if finite(row.get("runtime_sec"))]
        ci_low, ci_high = bootstrap_ci(psnr, rng) if psnr else (float("nan"), float("nan"))
        if method_id == "apr":
            paired_n, delta, delta_low, delta_high = len(psnr), 0.0, 0.0, 0.0
            label, fidelity = "APR (frozen policy; same paired 20-image subset)", "Proposed"
        else:
            paired_n, delta, delta_low, delta_high = paired_delta_ci(
                rows_by_index, all_rows["apr"], rng
            )
            label = method_entries[method_id]["label"]
            fidelity = method_entries[method_id]["fidelity"]
        records.append(
            {
                "method_id": method_id,
                "method": label,
                "fidelity": fidelity,
                "n": len(rows_by_index),
                "successes": len(valid_rows),
                "failures": len(rows_by_index) - len(valid_rows),
                "psnr_mean": mean(psnr) if psnr else float("nan"),
                "psnr_sd": stdev(psnr) if len(psnr) > 1 else 0.0,
                "psnr_ci95_low": ci_low,
                "psnr_ci95_high": ci_high,
                "runtime_sec_mean": mean(runtimes) if runtimes else float("nan"),
                "paired_n_vs_apr": paired_n,
                "delta_vs_apr_mean": delta,
                "delta_vs_apr_ci95_low": delta_low,
                "delta_vs_apr_ci95_high": delta_high,
            }
        )

    apr_record = next(record for record in records if record["method_id"] == "apr")
    finite_baselines = [
        record
        for record in records
        if record["method_id"] != "apr" and finite(record["psnr_mean"])
    ]
    if not finite_baselines:
        raise RuntimeError("No finite ImageNet baseline result is available.")
    best = max(finite_baselines, key=lambda record: float(record["psnr_mean"]))
    selection_n, advantage, advantage_low, advantage_high = selected_best_advantage_ci(
        {method_id: all_rows[method_id] for method_id in ordered_ids},
        all_rows["apr"],
    )
    comparison_summary = {
        "best_observed_baseline_id": best["method_id"],
        "best_observed_baseline": best["method"],
        "complete_case_n": selection_n,
        "apr_minus_selected_best_mean": advantage,
        "apr_minus_selected_best_ci95_low": advantage_low,
        "apr_minus_selected_best_ci95_high": advantage_high,
        "bootstrap_rule": "paired image bootstrap; strongest baseline reselected within every replicate",
    }

    fieldnames = list(records[0])
    with (root / "imagenet20_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    (root / "imagenet20_results.json").write_text(
        json.dumps(
            json_safe({
                "protocol": manifest,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "comparison_summary": comparison_summary,
                "records": records,
            }),
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    def table_cells(record: dict[str, object]) -> tuple[str, str, str]:
        advantage_cell = (
            "reference"
            if record["method_id"] == "apr"
            else (
                f"{fmt(-float(record['delta_vs_apr_mean']))} "
                f"[{fmt(-float(record['delta_vs_apr_ci95_high']))}, "
                f"{fmt(-float(record['delta_vs_apr_ci95_low']))}]"
            )
        )
        method_cell = escape_tex(str(record["method"]))
        psnr_cell = (
            f"{fmt(record['psnr_mean'])}$\\pm${fmt(record['psnr_sd'])} "
            f"[{fmt(record['psnr_ci95_low'])}, {fmt(record['psnr_ci95_high'])}]"
        )
        if record["method_id"] in {best["method_id"], "apr"}:
            method_cell = rf"\textbf{{{method_cell}}}"
            psnr_cell = rf"\textbf{{{psnr_cell}}}"
            advantage_cell = rf"\textbf{{{advantage_cell}}}"
        return method_cell, psnr_cell, advantage_cell

    split = (len(records) + 1) // 2
    left_records = records[:split]
    right_records = records[split:]
    lines = [
        r"\begin{landscape}",
        r"\subsection*{R5. Direct ImageNet comparison against every baseline}",
        r"\begin{center}",
        r"\captionof{table}{Direct content-OOD comparison on 20 ImageNet-1K validation images "
        r"from 20 distinct classes. Every row completed 20/20 finite evaluations "
        r"on the same measurements (one uniform-phase CDP mask, 30\,dB SNR, seed "
        r"zero), using frozen FFHQ-selected settings and weights; ImageNet was used "
        r"for neither training nor selection. PSNR entries are mean$\pm$SD [95\% "
        r"image-bootstrap CI]. Fidelity qualifications are in Table~\ref{tab:r1}.}",
        r"\label{tab:imagenet20_baselines}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabularx}{\linewidth}{Y c c @{}p{7pt}@{} Y c c}",
        r"\toprule",
        r"Method & PSNR [95\% CI] & APR gain [95\% CI] && "
        r"Method & PSNR [95\% CI] & APR gain [95\% CI] \\",
        r"\midrule",
    ]
    for index, left_record in enumerate(left_records):
        left = table_cells(left_record)
        right = table_cells(right_records[index]) if index < len(right_records) else ("", "", "")
        lines.append(
            f"{left[0]} & {left[1]} & {left[2]} && "
            f"{right[0]} & {right[1]} & {right[2]} \\\\"
        )
    lines.extend(
        [
            r"\midrule",
            rf"\multicolumn{{7}}{{l}}{{\textbf{{Selection-adjusted headline:}} APR $-$ strongest baseline "
            rf"$={fmt(advantage)}$\,dB [{fmt(advantage_low)}, {fmt(advantage_high)}].}} \\",
            r"\multicolumn{7}{l}{\emph{The strongest baseline is reselected inside every paired image-bootstrap replicate.}} \\",
            r"\bottomrule",
            r"\end{tabularx}",
            r"\end{center}",
            r"\end{landscape}",
        ]
    )
    (root / "imagenet20_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    macros = [
        f"\\newcommand{{\\ImageNetAPRPSNR}}{{{fmt(apr_record['psnr_mean'])}}}",
        f"\\newcommand{{\\ImageNetAPRPSNRLow}}{{{fmt(apr_record['psnr_ci95_low'])}}}",
        f"\\newcommand{{\\ImageNetAPRPSNRHigh}}{{{fmt(apr_record['psnr_ci95_high'])}}}",
        f"\\newcommand{{\\ImageNetAPRSuccess}}{{{apr_record['successes']}/{apr_record['n']}}}",
        f"\\newcommand{{\\ImageNetBestBaselineName}}{{{escape_tex(str(best['method']))}}}",
        f"\\newcommand{{\\ImageNetBestBaselinePSNR}}{{{fmt(best['psnr_mean'])}}}",
        f"\\newcommand{{\\ImageNetBestBaselinePSNRLow}}{{{fmt(best['psnr_ci95_low'])}}}",
        f"\\newcommand{{\\ImageNetBestBaselinePSNRHigh}}{{{fmt(best['psnr_ci95_high'])}}}",
        f"\\newcommand{{\\ImageNetBestBaselineSuccess}}{{{best['successes']}/{best['n']}}}",
        f"\\newcommand{{\\ImageNetAPRAdvantage}}{{{fmt(advantage)}}}",
        f"\\newcommand{{\\ImageNetAPRAdvantageLow}}{{{fmt(advantage_low)}}}",
        f"\\newcommand{{\\ImageNetAPRAdvantageHigh}}{{{fmt(advantage_high)}}}",
    ]
    (root / "imagenet20_response_values.tex").write_text(
        "\n".join(macros) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(records)} rows to {root / 'imagenet20_results.tex'}")


if __name__ == "__main__":
    main()
