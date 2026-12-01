#!/usr/bin/env python3
"""Summarize paired FFHQ-20 resolution-transfer results for APR and baselines."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean, stdev


EXPECTED_N = 20
RESOLUTIONS = (256, 512)
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260728


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", type=Path, required=True)
    result.add_argument("--apr-root", type=Path, required=True)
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
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def bootstrap_mean_ci(values: list[float], rng: random.Random) -> tuple[float, float]:
    draws = [mean(values[rng.randrange(len(values))] for _ in values) for _ in range(BOOTSTRAP_REPLICATES)]
    return percentile(draws, 0.025), percentile(draws, 0.975)


def paired_ci(values: list[float], rng: random.Random) -> tuple[float, float, float]:
    low, high = bootstrap_mean_ci(values, rng)
    return mean(values), low, high


def selected_best_advantage(
    all_rows: dict[str, dict[int, dict[int, dict[str, object]]]],
    method_ids: list[str],
    resolution: int,
) -> dict[str, object]:
    """Bootstrap APR minus the strongest panel baseline, reselecting each draw."""

    indices = list(range(EXPECTED_N))
    apr = {index: float(all_rows["apr"][resolution][index]["phase_psnr_db"]) for index in indices}
    methods = {
        method_id: {
            index: float(all_rows[method_id][resolution][index]["phase_psnr_db"])
            for index in indices
        }
        for method_id in method_ids
    }
    observed_winner = max(method_ids, key=lambda method_id: mean(methods[method_id].values()))
    observed = mean(apr.values()) - mean(methods[observed_winner].values())
    rng = random.Random(BOOTSTRAP_SEED + resolution)
    draws = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = [indices[rng.randrange(EXPECTED_N)] for _ in indices]
        draws.append(
            mean(apr[index] for index in sampled)
            - max(mean(values[index] for index in sampled) for values in methods.values())
        )
    return {
        "resolution": resolution,
        "observed_best_method_id": observed_winner,
        "apr_minus_selected_best_mean": observed,
        "apr_minus_selected_best_ci95_low": percentile(draws, 0.025),
        "apr_minus_selected_best_ci95_high": percentile(draws, 0.975),
        "bootstrap_rule": "paired image bootstrap; strongest panel baseline reselected within every replicate",
    }


def load_rows(paths: list[Path]) -> dict[int, dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(paths):
        rows.extend(json.loads(path.read_text(encoding="utf-8"))["rows"])
    return {int(row["sample_index"]): row for row in rows if int(row["sample_index"]) < EXPECTED_N}


def fmt(value: float) -> str:
    return "--" if not finite(value) else f"{value:.2f}"


def escape_tex(value: str) -> str:
    return value.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def main() -> None:
    args = parser().parse_args()
    root = args.root.resolve()
    apr_root = args.apr_root.resolve()
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    methods = manifest["methods"]
    expected_names = [Path(path).name for path in manifest["image_paths"]]
    rows: dict[str, dict[int, dict[int, dict[str, object]]]] = {"apr": {}}

    for resolution in RESOLUTIONS:
        apr_rows = load_rows(list((apr_root / "ffhq" / f"r{resolution}").glob("chunk_*/report.json")))
        if sorted(apr_rows) != list(range(EXPECTED_N)):
            raise RuntimeError(f"APR r{resolution} is incomplete")
        if [Path(str(apr_rows[i]["image_path"])).name for i in range(EXPECTED_N)] != expected_names:
            raise RuntimeError(f"APR r{resolution} uses a different FFHQ image bank")
        rows["apr"][resolution] = apr_rows

    for method_id in methods:
        rows[method_id] = {}
        for resolution in RESOLUTIONS:
            method_rows = load_rows(list((root / method_id / f"r{resolution}").glob("chunk_*/report.json")))
            if sorted(method_rows) != list(range(EXPECTED_N)):
                raise RuntimeError(f"{method_id} r{resolution} is incomplete")
            if [Path(str(method_rows[i]["image_path"])).name for i in range(EXPECTED_N)] != expected_names:
                raise RuntimeError(f"{method_id} r{resolution} uses a different FFHQ image bank")
            rows[method_id][resolution] = method_rows

    rng = random.Random(BOOTSTRAP_SEED)
    records: list[dict[str, object]] = []
    ordered_ids = list(methods) + ["apr"]
    for method_id in ordered_ids:
        label = "APR (frozen policy; same FFHQ-20 subset)" if method_id == "apr" else methods[method_id]["label"]
        record: dict[str, object] = {"method_id": method_id, "method": label}
        values_by_resolution: dict[int, dict[int, float]] = {}
        for resolution in RESOLUTIONS:
            method_rows = rows[method_id][resolution]
            valid = {
                index: float(row["phase_psnr_db"])
                for index, row in method_rows.items()
                if successful(row)
            }
            if len(valid) != EXPECTED_N:
                raise RuntimeError(f"{method_id} r{resolution} has {len(valid)}/{EXPECTED_N} finite successes")
            values_by_resolution[resolution] = valid
            values = [valid[index] for index in range(EXPECTED_N)]
            low, high = bootstrap_mean_ci(values, rng)
            record.update(
                {
                    f"r{resolution}_successes": len(values),
                    f"r{resolution}_psnr_mean": mean(values),
                    f"r{resolution}_psnr_sd": stdev(values),
                    f"r{resolution}_psnr_ci95_low": low,
                    f"r{resolution}_psnr_ci95_high": high,
                }
            )
            if method_id == "apr":
                advantage = (0.0, 0.0, 0.0)
            else:
                deltas = [
                    float(rows["apr"][resolution][index]["phase_psnr_db"]) - valid[index]
                    for index in range(EXPECTED_N)
                ]
                advantage = paired_ci(deltas, rng)
            record.update(
                {
                    f"r{resolution}_apr_advantage_mean": advantage[0],
                    f"r{resolution}_apr_advantage_ci95_low": advantage[1],
                    f"r{resolution}_apr_advantage_ci95_high": advantage[2],
                }
            )
        resolution_deltas = [
            values_by_resolution[512][index] - values_by_resolution[256][index]
            for index in range(EXPECTED_N)
        ]
        delta, delta_low, delta_high = paired_ci(resolution_deltas, rng)
        record.update(
            {
                "r512_minus_r256_mean": delta,
                "r512_minus_r256_ci95_low": delta_low,
                "r512_minus_r256_ci95_high": delta_high,
            }
        )
        records.append(record)

    selection_summary = {
        f"r{resolution}": selected_best_advantage(rows, list(methods), resolution)
        for resolution in RESOLUTIONS
    }

    with (root / "ffhq20_resolution_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (root / "ffhq20_resolution_results.json").write_text(
        json.dumps(
            {
                "protocol": manifest,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "postprocessor_sha256": __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest(),
                "selection_adjusted_summary": selection_summary,
                "records": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    lines = [
        r"\begin{center}",
        r"\captionof{table}{Paired grid-size transfer on FFHQ images 00000--00019. All methods use one uniform-phase CDP mask, 30\,dB SNR, seed zero, and frozen settings/weights. The 512 inputs are resized from the same FFHQ-256 sources, so this evaluates grid transfer rather than native-detail recovery. Values are mean$\pm$SD [paired image-bootstrap 95\% CI]; every row must complete 20/20 samples at both grids.}",
        r"\label{tab:ffhq20_resolution_baselines}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.7pt}",
        r"\begin{tabularx}{\linewidth}{Y c c c c c}",
        r"\toprule",
        r"Method & PSNR 256 & PSNR 512 & $\Delta_{512-256}$ & APR gain 256 & APR gain 512 \\",
        r"\midrule",
    ]
    for record in records:
        def metric(resolution: int) -> str:
            prefix = f"r{resolution}_psnr"
            return (
                f"{fmt(float(record[prefix + '_mean']))}"
                f"$\\pm${fmt(float(record[prefix + '_sd']))} "
                f"[{fmt(float(record[prefix + '_ci95_low']))}, "
                f"{fmt(float(record[prefix + '_ci95_high']))}]"
            )

        def interval(prefix: str) -> str:
            return (
                f"{fmt(float(record[prefix + '_mean']))} "
                f"[{fmt(float(record[prefix + '_ci95_low']))}, {fmt(float(record[prefix + '_ci95_high']))}]"
            )

        cells = [
            escape_tex(str(record["method"])),
            metric(256),
            metric(512),
            interval("r512_minus_r256"),
            "reference" if record["method_id"] == "apr" else interval("r256_apr_advantage"),
            "reference" if record["method_id"] == "apr" else interval("r512_apr_advantage"),
        ]
        if record["method_id"] == "apr":
            cells = [rf"\textbf{{{cell}}}" for cell in cells]
        lines.append(" & ".join(cells) + r" \\")
    summary256 = selection_summary["r256"]
    summary512 = selection_summary["r512"]
    lines.extend(
        [
            r"\midrule",
            rf"\multicolumn{{6}}{{l}}{{Selection-adjusted APR advantage over the strongest panel baseline: "
            rf"256: {fmt(float(summary256['apr_minus_selected_best_mean']))}\,dB "
            rf"[{fmt(float(summary256['apr_minus_selected_best_ci95_low']))}, {fmt(float(summary256['apr_minus_selected_best_ci95_high']))}]; "
            rf"512: {fmt(float(summary512['apr_minus_selected_best_mean']))}\,dB "
            rf"[{fmt(float(summary512['apr_minus_selected_best_ci95_low']))}, {fmt(float(summary512['apr_minus_selected_best_ci95_high']))}].}} \\",
            r"\bottomrule",
            r"\end{tabularx}",
            r"\end{center}",
        ]
    )
    (root / "ffhq20_resolution_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    markdown = [
        "| Method | PSNR 256 | PSNR 512 | Δ 512−256 | APR gain 256 | APR gain 512 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for record in records:
        def md_metric(resolution: int) -> str:
            prefix = f"r{resolution}_psnr"
            return (
                f"{fmt(float(record[prefix + '_mean']))} ± {fmt(float(record[prefix + '_sd']))} "
                f"[{fmt(float(record[prefix + '_ci95_low']))}, {fmt(float(record[prefix + '_ci95_high']))}]"
            )

        def md_interval(prefix: str) -> str:
            return (
                f"{fmt(float(record[prefix + '_mean']))} "
                f"[{fmt(float(record[prefix + '_ci95_low']))}, {fmt(float(record[prefix + '_ci95_high']))}]"
            )

        markdown.append(
            "| "
            + " | ".join(
                [
                    str(record["method"]),
                    md_metric(256),
                    md_metric(512),
                    md_interval("r512_minus_r256"),
                    "reference" if record["method_id"] == "apr" else md_interval("r256_apr_advantage"),
                    "reference" if record["method_id"] == "apr" else md_interval("r512_apr_advantage"),
                ]
            )
            + " |"
        )
    markdown.extend(
        [
            "",
            "All rows use the same FFHQ images 00000–00019, one uniform-phase mask, 30 dB SNR, seed zero, and frozen settings/weights. The 512 inputs are resized from FFHQ-256 sources, so this tests grid-size transfer rather than native-detail recovery.",
        ]
    )
    (root / "ffhq20_resolution_results.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")

    macros = [
        f"\\newcommand{{\\FFHQResolutionAPRPSNRTwoFiftySix}}{{{fmt(float(records[-1]['r256_psnr_mean']))}}}",
        f"\\newcommand{{\\FFHQResolutionAPRPSNRFiveTwelve}}{{{fmt(float(records[-1]['r512_psnr_mean']))}}}",
        f"\\newcommand{{\\FFHQResolutionBestName}}{{{escape_tex(str(methods[summary256['observed_best_method_id']]['label']))}}}",
        f"\\newcommand{{\\FFHQResolutionAdjustedGainTwoFiftySix}}{{{fmt(float(summary256['apr_minus_selected_best_mean']))}}}",
        f"\\newcommand{{\\FFHQResolutionAdjustedGainTwoFiftySixLow}}{{{fmt(float(summary256['apr_minus_selected_best_ci95_low']))}}}",
        f"\\newcommand{{\\FFHQResolutionAdjustedGainTwoFiftySixHigh}}{{{fmt(float(summary256['apr_minus_selected_best_ci95_high']))}}}",
        f"\\newcommand{{\\FFHQResolutionAdjustedGainFiveTwelve}}{{{fmt(float(summary512['apr_minus_selected_best_mean']))}}}",
        f"\\newcommand{{\\FFHQResolutionAdjustedGainFiveTwelveLow}}{{{fmt(float(summary512['apr_minus_selected_best_ci95_low']))}}}",
        f"\\newcommand{{\\FFHQResolutionAdjustedGainFiveTwelveHigh}}{{{fmt(float(summary512['apr_minus_selected_best_ci95_high']))}}}",
    ]
    (root / "ffhq20_resolution_response_values.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} paired method rows under {root}")


if __name__ == "__main__":
    main()
