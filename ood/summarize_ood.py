#!/usr/bin/env python3
"""Aggregate chunked B12 OOD reports into reviewer-ready tables."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev


METRICS = [
    "init_phase_psnr_db",
    "phase_psnr_db",
    "rel_error_phase_aligned",
    "measurement_residual",
    "runtime_sec",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/ood/b12"))
    parser.add_argument("--expected-n", type=int, default=0)
    return parser


def ci95(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return 1.96 * stdev(values) / math.sqrt(len(values))


def stats(values: list[float]) -> dict[str, float]:
    return {
        "mean": mean(values),
        "sd": stdev(values) if len(values) > 1 else 0.0,
        "ci95": ci95(values),
    }


def successful(row: dict) -> bool:
    try:
        return all(math.isfinite(float(row[metric])) for metric in METRICS)
    except (KeyError, TypeError, ValueError):
        return False


def load_groups(root: Path) -> tuple[dict[tuple[str, int], list[dict]], dict[tuple[str, int], Counter]]:
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    actions: dict[tuple[str, int], Counter] = defaultdict(Counter)
    seen: dict[tuple[str, int], set[int]] = defaultdict(set)
    reports = sorted(root.glob("*/*/chunk_*/report.json"))
    if not reports:
        raise FileNotFoundError(f"No chunk reports found under {root}.")

    for report_path in reports:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        resolution_dir = report_path.parents[1].name
        dataset = report_path.parents[2].name
        resolution = int(resolution_dir.removeprefix("r"))
        key = (dataset, resolution)
        for row in payload["rows"]:
            sample_index = int(row["sample_index"])
            if sample_index in seen[key]:
                raise ValueError(f"Duplicate sample {sample_index} in {dataset} r{resolution}.")
            seen[key].add(sample_index)
            groups[key].append(row)
        action_summary = payload.get("action_summary", {})
        for family in ("solver", "likelihood", "prior"):
            for name, count in action_summary.get(f"{family}_counts", {}).items():
                actions[key][f"{family}:{name}"] += int(count)
    for rows in groups.values():
        rows.sort(key=lambda row: int(row["sample_index"]))
    return dict(groups), dict(actions)


def summarize_groups(
    groups: dict[tuple[str, int], list[dict]], expected_n: int
) -> list[dict[str, object]]:
    output = []
    for (dataset, resolution), rows in sorted(groups.items()):
        if expected_n and len(rows) != expected_n:
            raise ValueError(
                f"{dataset} r{resolution} has {len(rows)} rows; expected {expected_n}."
            )
        valid_rows = [item for item in rows if successful(item)]
        if not valid_rows:
            raise ValueError(f"{dataset} r{resolution} has no finite successful rows.")
        row: dict[str, object] = {
            "dataset": dataset,
            "resolution": resolution,
            "n": len(rows),
            "successes": len(valid_rows),
            "failures": len(rows) - len(valid_rows),
        }
        for metric in METRICS:
            metric_stats = stats([float(item[metric]) for item in valid_rows])
            for suffix, value in metric_stats.items():
                row[f"{metric}_{suffix}"] = value
        gains = [
            float(item["phase_psnr_db"]) - float(item["init_phase_psnr_db"])
            for item in valid_rows
        ]
        for suffix, value in stats(gains).items():
            row[f"psnr_gain_db_{suffix}"] = value
        output.append(row)
    return output


def paired_contrasts(groups: dict[tuple[str, int], list[dict]]) -> list[dict[str, object]]:
    output = []
    datasets = sorted({dataset for dataset, _ in groups})
    for dataset in datasets:
        anchor = {
            int(row["sample_index"]): row
            for row in groups.get((dataset, 256), [])
            if successful(row)
        }
        if not anchor:
            continue
        for resolution in (128, 512):
            target = {
                int(row["sample_index"]): row
                for row in groups.get((dataset, resolution), [])
                if successful(row)
            }
            common = sorted(set(anchor) & set(target))
            if not common:
                continue
            values = [
                float(target[index]["phase_psnr_db"])
                - float(anchor[index]["phase_psnr_db"])
                for index in common
            ]
            contrast_stats = stats(values)
            output.append(
                {
                    "contrast": f"{dataset}: r{resolution} - r256",
                    "type": "paired resolution transfer",
                    "n": len(values),
                    "delta_psnr_db_mean": contrast_stats["mean"],
                    "delta_psnr_db_sd": contrast_stats["sd"],
                    "delta_psnr_db_ci95": contrast_stats["ci95"],
                }
            )

    ffhq = [row for row in groups.get(("ffhq", 256), []) if successful(row)]
    imagenet = [row for row in groups.get(("imagenet", 256), []) if successful(row)]
    if ffhq and imagenet:
        ffhq_values = [float(row["phase_psnr_db"]) for row in ffhq]
        imagenet_values = [float(row["phase_psnr_db"]) for row in imagenet]
        delta = mean(imagenet_values) - mean(ffhq_values)
        se = math.sqrt(
            (
                stdev(imagenet_values) ** 2 / len(imagenet_values)
                if len(imagenet_values) > 1
                else 0.0
            )
            + (stdev(ffhq_values) ** 2 / len(ffhq_values) if len(ffhq_values) > 1 else 0.0)
        )
        output.append(
            {
                "contrast": "imagenet r256 - ffhq r256",
                "type": "independent content OOD",
                "n": f"{len(imagenet_values)}+{len(ffhq_values)}",
                "delta_psnr_db_mean": delta,
                "delta_psnr_db_sd": "",
                "delta_psnr_db_ci95": 1.96 * se,
            }
        )
    return output


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(mean_value: object, sd_value: object) -> str:
    return f"{float(mean_value):.2f} $\\pm$ {float(sd_value):.2f}"


def fmt_with_ci(mean_value: object, sd_value: object, ci_value: object, digits: int = 2) -> str:
    return (
        f"{float(mean_value):.{digits}f} $\\pm$ {float(sd_value):.{digits}f} "
        f"[$\\pm${float(ci_value):.{digits}f}]"
    )


def write_latex(summary_rows: list[dict[str, object]], path: Path) -> None:
    lines = [
        "% Auto-generated by ood/summarize_ood.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\caption{ImageNet content OOD and grid-resolution transfer of the frozen proposed policy. "
        "All conditions use the same reconstruction budget, mask distribution, noise level, "
        "and checkpoints. Values are mean $\\pm$ sample SD [$\\pm$95\\% CI half-width]; "
        "summary metrics use successful finite samples, and a failure is any sample with a "
        "missing or non-finite reported metric.}",
        "\\label{tab:ood_transfer}",
        "\\begin{tabular}{llclllr}",
        "\\toprule",
        "Dataset & Grid & Success/$N$ & PSNR (dB) & $\\Delta$ init (dB) & "
        "Meas. residual & Fail. \\\\",
        "\\midrule",
    ]
    for row in summary_rows:
        dataset = {
            "ffhq": "FFHQ",
            "imagenet": "ImageNet-1K",
        }.get(str(row["dataset"]), str(row["dataset"]).replace("_", "\\_"))
        residual = (
            f"{float(row['measurement_residual_mean']):.3e} $\\pm$ "
            f"{float(row['measurement_residual_sd']):.3e} "
            f"[$\\pm${float(row['measurement_residual_ci95']):.3e}]"
        )
        lines.append(
            f"{dataset} & {row['resolution']}$\\times${row['resolution']} & "
            f"{row['successes']}/{row['n']} & "
            f"{fmt_with_ci(row['phase_psnr_db_mean'], row['phase_psnr_db_sd'], row['phase_psnr_db_ci95'])} & "
            f"{fmt_with_ci(row['psnr_gain_db_mean'], row['psnr_gain_db_sd'], row['psnr_gain_db_ci95'])} & "
            f"{residual} & {row['failures']} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_response_macros(
    summary_rows: list[dict[str, object]],
    contrasts: list[dict[str, object]],
    path: Path,
) -> None:
    summaries = {
        (str(row["dataset"]), int(row["resolution"])): row
        for row in summary_rows
    }
    contrast_rows = {str(row["contrast"]): row for row in contrasts}
    required_summaries = [("ffhq", 128), ("ffhq", 256), ("ffhq", 512), ("imagenet", 256)]
    missing = [key for key in required_summaries if key not in summaries]
    if missing:
        raise ValueError(f"Cannot write reviewer macros; missing OOD conditions: {missing}")
    required_contrasts = [
        "ffhq: r128 - r256",
        "ffhq: r512 - r256",
        "imagenet r256 - ffhq r256",
    ]
    missing_contrasts = [key for key in required_contrasts if key not in contrast_rows]
    if missing_contrasts:
        raise ValueError(f"Cannot write reviewer macros; missing contrasts: {missing_contrasts}")

    def command(
        name: str,
        value: object,
        digits: int = 2,
        signed: bool = False,
    ) -> str:
        sign = "+" if signed else ""
        return f"\\newcommand{{\\{name}}}{{{float(value):{sign}.{digits}f}}}"

    lines = ["% Auto-generated by ood/summarize_ood.py; do not edit."]
    resolution_names = {
        128: "OneTwentyEight",
        256: "TwoFiftySix",
        512: "FiveTwelve",
    }
    for resolution in (128, 256, 512):
        row = summaries[("ffhq", resolution)]
        macro_resolution = resolution_names[resolution]
        lines.extend(
            [
                command(f"OODFFHQ{macro_resolution}PSNR", row["phase_psnr_db_mean"]),
                command(f"OODFFHQ{macro_resolution}PSNRCI", row["phase_psnr_db_ci95"]),
                f"\\newcommand{{\\OODFFHQ{macro_resolution}Failures}}{{{row['failures']}/{row['n']}}}",
            ]
        )
    imagenet = summaries[("imagenet", 256)]
    lines.extend(
        [
            command("OODImageNetTwoFiftySixPSNR", imagenet["phase_psnr_db_mean"]),
            command("OODImageNetTwoFiftySixPSNRCI", imagenet["phase_psnr_db_ci95"]),
            command("OODImageNetTwoFiftySixGain", imagenet["psnr_gain_db_mean"]),
            command("OODImageNetTwoFiftySixGainCI", imagenet["psnr_gain_db_ci95"]),
            f"\\newcommand{{\\OODImageNetTwoFiftySixFailures}}{{{imagenet['failures']}/{imagenet['n']}}}",
        ]
    )
    for macro_prefix, contrast_name in (
        ("OODResolutionOneTwentyEightDelta", "ffhq: r128 - r256"),
        ("OODResolutionFiveTwelveDelta", "ffhq: r512 - r256"),
        ("OODContentDelta", "imagenet r256 - ffhq r256"),
    ):
        row = contrast_rows[contrast_name]
        lines.extend(
            [
                command(macro_prefix, row["delta_psnr_db_mean"], signed=True),
                command(f"{macro_prefix}CI", row["delta_psnr_db_ci95"]),
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    root = args.root.expanduser().resolve()
    groups, actions = load_groups(root)
    summaries = summarize_groups(groups, args.expected_n)
    contrasts = paired_contrasts(groups)
    write_csv(summaries, root / "ood_results.csv")
    write_csv(contrasts, root / "ood_contrasts.csv")
    write_csv(
        [
            {
                "dataset": dataset,
                "resolution": resolution,
                **dict(sorted(counts.items())),
            }
            for (dataset, resolution), counts in sorted(actions.items())
        ],
        root / "ood_action_counts.csv",
    )
    write_latex(summaries, root / "ood_results.tex")
    try:
        write_response_macros(summaries, contrasts, root / "ood_response_values.tex")
    except ValueError as error:  # partial runs (e.g. ImageNet only) have no FFHQ contrasts
        print(f"[summarize] skipped response macros: {error}")
    (root / "ood_results.json").write_text(
        json.dumps({"conditions": summaries, "contrasts": contrasts}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote OOD tables and contrasts under {root}")


if __name__ == "__main__":
    main()
