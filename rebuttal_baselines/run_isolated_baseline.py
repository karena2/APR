from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import mean, pstdev

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.baseline_instrumentation import summarize_instrumentation
from utils.io import write_json


CONTROLLED_FLAGS = ("--start-index", "--max-samples", "--save-dir")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a baseline in chunks and recursively bisect failed chunks so "
            "exceptions become per-sample failure rows instead of aborting a seed."
        )
    )
    parser.add_argument("--script", required=True)
    parser.add_argument("--start-index", type=int, required=True)
    parser.add_argument("--max-samples", type=int, required=True)
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--chunk-size", type=int, default=25)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def clean_reason(process: subprocess.CompletedProcess[str]) -> str:
    text = process.stderr.strip() or process.stdout.strip()
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    return (lines[-1] if lines else f"returncode={process.returncode}")[-2000:]


def summarize_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    instrumentation_summary = summarize_instrumentation(rows)
    successes = [row for row in rows if not str(row.get("failure_type", "")).strip()]
    summary: dict[str, object] = {"num_samples": len(rows)}
    for name in (
        "phase_psnr_db",
        "measurement_residual",
        "runtime_sec",
        "iterations",
        "prior_calls",
    ):
        values = [
            float(row[name])
            for row in successes
            if row.get(name) not in (None, "")
        ]
        if values:
            summary[f"{name}_mean"] = float(mean(values))
            summary[f"{name}_std"] = (
                float(pstdev(values)) if len(values) > 1 else 0.0
            )
    summary.update(instrumentation_summary)
    return summary


def write_union_csv(rows: list[dict[str, object]], path: Path) -> None:
    preferred = [
        "sample_index",
        "image_path",
        "phase_psnr_db",
        "measurement_residual",
        "runtime_sec",
        "iterations",
        "forward_calls",
        "adjoint_calls",
        "operator_evaluations",
        "prior_calls",
        "peak_memory_mb",
        "failure_type",
        "failure_reason",
        "instrumentation_batch_size",
        "batch_runtime_sec",
    ]
    observed = {key for row in rows for key in row}
    fieldnames = [name for name in preferred if name in observed]
    fieldnames.extend(sorted(observed.difference(fieldnames)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = build_parser()
    args, runner_args = parser.parse_known_args()
    if runner_args and runner_args[0] == "--":
        runner_args = runner_args[1:]
    if args.max_samples < 1 or args.chunk_size < 1:
        parser.error("--max-samples and --chunk-size must be positive.")
    for flag in CONTROLLED_FLAGS:
        if flag in runner_args:
            parser.error(f"{flag} is controlled by the isolation wrapper.")

    script = Path(args.script)
    if not script.is_absolute():
        script = (ROOT_DIR / script).resolve()
    if not script.exists():
        raise FileNotFoundError(script)
    output_dir = Path(args.save_dir)
    chunks_dir = output_dir / "_isolated_chunks"
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    logs: list[dict[str, object]] = []
    representative: dict[str, object] | None = None
    commands: list[list[str]] = []

    def execute_range(start: int, count: int) -> None:
        nonlocal representative
        chunk_dir = chunks_dir / f"{start:06d}_{count:04d}"
        command = [
            str(args.python),
            str(script),
            *runner_args,
            "--start-index",
            str(start),
            "--max-samples",
            str(count),
            "--save-dir",
            str(chunk_dir),
        ]
        commands.append(command)
        if args.dry_run:
            print(" ".join(command))
            return
        process = subprocess.run(
            command,
            cwd=ROOT_DIR,
            text=True,
            capture_output=True,
            check=False,
        )
        report_path = chunk_dir / "report.json"
        if process.returncode == 0 and report_path.exists():
            with report_path.open("r", encoding="utf-8") as handle:
                report = json.load(handle)
            representative = representative or report
            rows.extend(report.get("rows", []))
            logs.extend(report.get("logs", []))
            masks_path = chunk_dir / "operator_masks.pt"
            destination = output_dir / "operator_masks.pt"
            if masks_path.exists() and not destination.exists():
                shutil.copy2(masks_path, destination)
            return
        if count > 1:
            left = count // 2
            execute_range(start, left)
            execute_range(start + left, count - left)
            return
        rows.append(
            {
                "sample_index": int(start),
                "image_path": "",
                "failure_type": "SubprocessFailure",
                "failure_reason": clean_reason(process),
                "forward_calls": None,
                "adjoint_calls": None,
                "operator_evaluations": None,
                "prior_calls": None,
                "peak_memory_mb": None,
                "runtime_sec": None,
                "instrumentation_batch_size": 1,
                "batch_runtime_sec": None,
            }
        )

    end = int(args.start_index) + int(args.max_samples)
    cursor = int(args.start_index)
    while cursor < end:
        count = min(int(args.chunk_size), end - cursor)
        execute_range(cursor, count)
        cursor += count

    if args.dry_run:
        return
    rows.sort(key=lambda row: int(row["sample_index"]))
    logs.sort(key=lambda item: int(item["sample_index"]))
    report = {
        key: value
        for key, value in (representative or {}).items()
        if key not in {"summary", "rows", "logs", "dataset"}
    }
    report.update(
        {
            "dataset": {
                "start_index": int(args.start_index),
                "num_selected_images": int(args.max_samples),
            },
            "summary": summarize_rows(rows),
            "rows": rows,
            "logs": logs,
            "isolation": {
                "strategy": "chunked execution with recursive bisection on failure",
                "chunk_size": int(args.chunk_size),
                "num_subprocess_invocations": len(commands),
                "failed_singletons": sum(
                    1 for row in rows if str(row.get("failure_type", "")).strip()
                ),
            },
        }
    )
    write_json(report, output_dir / "report.json")
    write_union_csv(rows, output_dir / "per_sample.csv")
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved isolated aggregate to: {output_dir}")


if __name__ == "__main__":
    main()
