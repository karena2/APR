from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _load_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return {row["method"]: row for row in csv.DictReader(handle)}


def _metric(row: dict[str, str], key: str) -> float:
    return float(row[key])


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Write a side-by-side comparison report from two benchmark CSV files.")
    parser.add_argument("--left-csv", required=True)
    parser.add_argument("--right-csv", required=True)
    parser.add_argument("--left-name", required=True)
    parser.add_argument("--right-name", required=True)
    parser.add_argument("--left-notes", default="")
    parser.add_argument("--right-notes", default="")
    parser.add_argument("--output", required=True)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    left_csv = Path(args.left_csv).resolve()
    right_csv = Path(args.right_csv).resolve()
    output_path = Path(args.output).resolve()

    left_rows = _load_rows(left_csv)
    right_rows = _load_rows(right_csv)

    shared_methods = sorted(set(left_rows) & set(right_rows), key=lambda method: -_metric(left_rows[method], "mean_final_psnr_db"))
    left_only = sorted(set(left_rows) - set(right_rows))
    right_only = sorted(set(right_rows) - set(left_rows))

    lines = [
        "# Benchmark Comparison",
        "",
        f"- Left: `{args.left_name}`",
        f"  Source: `{left_csv.as_posix()}`",
        f"- Right: `{args.right_name}`",
        f"  Source: `{right_csv.as_posix()}`",
    ]
    if args.left_notes:
        lines.append(f"- Left notes: {args.left_notes}")
    if args.right_notes:
        lines.append(f"- Right notes: {args.right_notes}")

    lines.extend(
        [
            "",
            "## Shared Methods",
            "",
            "| Method | Left PSNR (dB) | Right PSNR (dB) | Delta PSNR | Left Rel. Error | Right Rel. Error | Delta Rel. Error |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method in shared_methods:
        left = left_rows[method]
        right = right_rows[method]
        left_psnr = _metric(left, "mean_final_psnr_db")
        right_psnr = _metric(right, "mean_final_psnr_db")
        left_rel = _metric(left, "mean_final_rel_signal_error")
        right_rel = _metric(right, "mean_final_rel_signal_error")
        lines.append(
            f"| {method} | {left_psnr:.4f} | {right_psnr:.4f} | {left_psnr - right_psnr:+.4f} | "
            f"{left_rel:.6f} | {right_rel:.6f} | {left_rel - right_rel:+.6f} |"
        )

    if left_only:
        lines.extend(["", "## Left Only", ""])
        for method in left_only:
            lines.append(f"- `{method}`")
    if right_only:
        lines.extend(["", "## Right Only", ""])
        for method in right_only:
            lines.append(f"- `{method}`")

    if shared_methods:
        best_left = max(shared_methods, key=lambda method: _metric(left_rows[method], "mean_final_psnr_db"))
        best_right = max(shared_methods, key=lambda method: _metric(right_rows[method], "mean_final_psnr_db"))
        lines.extend(
            [
                "",
                "## Takeaways",
                "",
                f"- Best shared method on `{args.left_name}`: `{best_left}` with `{_metric(left_rows[best_left], 'mean_final_psnr_db'):.4f} dB`.",
                f"- Best shared method on `{args.right_name}`: `{best_right}` with `{_metric(right_rows[best_right], 'mean_final_psnr_db'):.4f} dB`.",
            ]
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Comparison report written to {output_path}")


if __name__ == "__main__":
    main()
