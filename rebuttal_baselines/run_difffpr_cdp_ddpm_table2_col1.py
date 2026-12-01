#!/usr/bin/env python3
"""Run and aggregate full DiffFPR-DDPM on paper Table 2, column 1."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rebuttal_baselines.run_difffpr_cdp_20x3 import (
    bank_hash,
    descriptive,
    diffusion_seed,
    read_json,
    resolve_repo_path,
    sha256_file,
    validation_paths,
    write_json,
)


DEFAULT_MANIFEST = Path(__file__).with_name(
    "difffpr_cdp_ddpm_table2_col1_manifest.json"
)
DEFAULT_LOCK = Path(__file__).with_name(
    "difffpr_cdp_ddpm_table2_col1_lock.json"
)


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    manifest = read_json(path.resolve())
    required = {
        ("protocol_id",): "difffpr_cdp_released_ddpm_table2_column1_v1",
        ("data", "split"): "validation",
        ("data", "start_index"): 0,
        ("data", "num_samples"): 500,
        ("measurement", "image_size"): 256,
        ("measurement", "num_masks"): 1,
        ("measurement", "mask_design"): "uniform_phase",
        ("measurement", "snr_db"): 30.0,
        ("measurement", "base_seed"): 0,
        ("inference", "diffusion_steps"): 1000,
        ("inference", "sampling_mode"): "released_code_ddpm",
        ("inference", "inner_raar_steps"): 1,
        ("inference", "raar_beta"): 0.75,
        ("inference", "diffusion_restarts_per_image"): 1,
        ("inference", "oracle_restart_selection"): False,
        ("checkpoint", "frozen"): True,
    }
    for keys, expected in required.items():
        value: Any = manifest
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if value != expected:
            raise ValueError(
                f"Protocol mismatch at {'.'.join(keys)}: "
                f"expected {expected!r}, got {value!r}."
            )
    paths = selected_paths(manifest)
    if len(paths) != 500 or paths[0].name != "00000.png" or paths[-1].name != "00499.png":
        raise ValueError("Expected the ordered FFHQ validation[0:500] bank.")
    chunk_size = int(manifest["data"]["chunk_size"])
    if chunk_size <= 0 or 500 % chunk_size:
        raise ValueError("chunk_size must be a positive divisor of 500.")
    return manifest


def selected_paths(manifest: dict[str, Any]) -> list[Path]:
    paths = validation_paths(manifest)
    start = int(manifest["data"]["start_index"])
    count = int(manifest["data"]["num_samples"])
    chosen = paths[start : start + count]
    if len(chosen) != count:
        raise ValueError(f"Requested {count} images but found {len(chosen)}.")
    return chosen


def source_paths() -> list[Path]:
    return [
        Path(__file__).resolve(),
        Path(__file__).with_name("run_difffpr_cdp_ddpm_table2_col1.sh").resolve(),
        DEFAULT_MANIFEST.resolve(),
        ROOT_DIR / "baselines" / "B6F_difffpr_cdp.py",
        ROOT_DIR / "blocks" / "reconstructors" / "difffpr_cdp" / "sampler.py",
        ROOT_DIR / "blocks" / "reconstructors" / "difffpr_cdp" / "config.py",
    ]


def current_lock(manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    paths = selected_paths(manifest)
    checkpoint = resolve_repo_path(manifest["checkpoint"]["path"])
    observed = sha256_file(checkpoint) if checkpoint.is_file() else None
    return {
        "schema_version": 1,
        "protocol_id": manifest["protocol_id"],
        "manifest_sha256": sha256_file(manifest_path.resolve()),
        "source_sha256": {
            path.relative_to(ROOT_DIR).as_posix(): sha256_file(path)
            for path in source_paths()
        },
        "evaluation_bank": {
            "range": [0, 500],
            "num_images": 500,
            "first": paths[0].relative_to(ROOT_DIR).as_posix(),
            "last": paths[-1].relative_to(ROOT_DIR).as_posix(),
            "sha256": bank_hash(paths),
        },
        "checkpoint": {
            "path": manifest["checkpoint"]["path"],
            "expected_sha256": manifest["checkpoint"]["sha256"],
            "observed_sha256": observed,
            "matches": observed == manifest["checkpoint"]["sha256"],
        },
        "paper_reference": manifest["paper_reference"],
        "selection_provenance": manifest["selection_provenance"],
        "disclosure": manifest["disclosure"],
    }


def require_lock(path: Path, manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run audit --write-lock first.")
    current = current_lock(manifest_path, manifest)
    if read_json(path) != current:
        raise RuntimeError("Protocol, data, source, or checkpoint changed after locking.")
    if not current["checkpoint"]["matches"]:
        raise RuntimeError("Official DiffFPR checkpoint hash mismatch.")
    return current


def chunk_ranges(manifest: dict[str, Any]) -> list[tuple[int, int]]:
    data = manifest["data"]
    start = int(data["start_index"])
    stop = start + int(data["num_samples"])
    size = int(data["chunk_size"])
    return [(index, min(index + size, stop)) for index in range(start, stop, size)]


def chunk_dir(manifest: dict[str, Any], start: int, stop: int) -> Path:
    return resolve_repo_path(manifest["output_root"]) / f"images_{start:05d}_{stop:05d}"


def command_for_chunk(
    manifest: dict[str, Any], start: int, stop: int, python_bin: str
) -> tuple[list[str], Path]:
    measurement = manifest["measurement"]
    inference = manifest["inference"]
    save_dir = chunk_dir(manifest, start, stop)
    command = [
        python_bin,
        manifest["method"]["script"],
        "--data-dir", manifest["data"]["root"],
        "--split", manifest["data"]["split"],
        "--start-index", str(start),
        "--max-samples", str(stop - start),
        "--save-dir", save_dir.relative_to(ROOT_DIR).as_posix(),
        "--checkpoint", manifest["checkpoint"]["path"],
        "--image-size", str(measurement["image_size"]),
        "--num-masks", str(measurement["num_masks"]),
        "--mask-design", measurement["mask_design"],
        "--snr-db", str(measurement["snr_db"]),
        "--seed", str(measurement["base_seed"]),
        "--precision", str(measurement["precision"]),
        "--device", measurement["device"],
        "--diffusion-steps", str(inference["diffusion_steps"]),
        "--sampling-mode", inference["sampling_mode"],
        "--inner-raar-steps", str(inference["inner_raar_steps"]),
        "--raar-beta", str(inference["raar_beta"]),
        "--eps", str(inference["eps"]),
        "--log-every", str(inference["log_every"]),
        "--no-save-figures",
    ]
    return command, save_dir


def read_chunk(manifest: dict[str, Any], start: int, stop: int) -> list[dict[str, str]]:
    directory = chunk_dir(manifest, start, stop)
    csv_path = directory / "per_sample.csv"
    report_path = directory / "report.json"
    progress_path = directory / "progress.json"
    masks_path = directory / "operator_masks.pt"
    for path in (csv_path, report_path, progress_path, masks_path):
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete chunk {directory}: missing {path.name}.")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = list(range(start, stop))
    if [int(row["sample_index"]) for row in rows] != expected:
        raise ValueError(f"{csv_path}: expected ordered indices {start}:{stop}.")
    report = read_json(report_path)
    progress = read_json(progress_path)
    if progress.get("status") != "complete" or progress.get("completed_sample_indices") != expected:
        raise ValueError(f"{progress_path}: chunk is not complete.")
    if report.get("model_provenance", {}).get("checkpoint_sha256") != manifest["checkpoint"]["sha256"]:
        raise ValueError(f"{report_path}: checkpoint hash mismatch.")
    if report.get("experiment", {}).get("measurement_seed") != 0:
        raise ValueError(f"{report_path}: base seed is not zero.")
    for row in rows:
        index = int(row["sample_index"])
        exact = {
            "measurement_seed": index,
            "diffusion_seed": diffusion_seed(0, index),
            "iterations": 1000,
            "denoiser_evaluations": 1000,
            "inner_raar_steps": 1,
            "forward_calls": 1000,
            "adjoint_calls": 1000,
            "operator_evaluations": 2000,
        }
        for key, value in exact.items():
            if int(row[key]) != value:
                raise ValueError(f"{csv_path}: sample {index}, invalid {key}.")
        if row["sampling_mode"] != "released_code_ddpm" or row.get("failure_type", "").strip():
            raise ValueError(f"{csv_path}: invalid or failed sample {index}.")
        for key in ("phase_psnr_db", "measurement_residual", "runtime_sec"):
            if not math.isfinite(float(row[key])):
                raise ValueError(f"{csv_path}: non-finite {key} at sample {index}.")
    return rows


def audit_action(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    lock = current_lock(manifest_path, manifest)
    print(json.dumps(lock, indent=2, sort_keys=True))
    if args.write_lock:
        if not lock["checkpoint"]["matches"]:
            raise RuntimeError("Cannot lock: official checkpoint is missing or wrong.")
        if args.lock.is_file() and read_json(args.lock.resolve()) != lock:
            raise RuntimeError(f"Refusing to overwrite mismatched lock {args.lock}.")
        write_json(args.lock.resolve(), lock)
        print(f"[LOCKED] {args.lock.resolve()}")


def run_action(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    require_lock(args.lock.resolve(), manifest_path, manifest)
    jobs = [command_for_chunk(manifest, start, stop, args.python) for start, stop in chunk_ranges(manifest)]
    for (start, stop), (command, directory) in zip(chunk_ranges(manifest), jobs):
        try:
            read_chunk(manifest, start, stop)
            print(f"[COMPLETE] {directory.name}")
            continue
        except FileNotFoundError:
            pass
        if directory.exists() and any(directory.iterdir()):
            raise RuntimeError(
                f"Partial chunk found at {directory}. Move or remove only that chunk, then rerun; completed chunks are preserved."
            )
        print(f"[READY] {shlex.join(command)}")
        if args.execute:
            directory.mkdir(parents=True, exist_ok=True)
            print(f"[START] {directory.name}", flush=True)
            subprocess.run(command, cwd=ROOT_DIR, check=True)
            read_chunk(manifest, start, stop)
            print(f"[PASS] {directory.name}", flush=True)
    if not args.execute:
        print("Preview only. Add --execute to run missing chunks.")


def aggregate_action(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    lock = require_lock(args.lock.resolve(), manifest_path, manifest)
    rows: list[dict[str, str]] = []
    for start, stop in chunk_ranges(manifest):
        rows.extend(read_chunk(manifest, start, stop))
    if len(rows) != 500:
        raise ValueError(f"Expected 500 rows, got {len(rows)}.")
    psnr = [float(row["phase_psnr_db"]) for row in rows]
    fields = ("phase_psnr_db", "measurement_residual", "runtime_sec", "peak_memory_mb")
    result = {
        "schema_version": 1,
        "protocol_id": manifest["protocol_id"],
        "manifest_sha256": lock["manifest_sha256"],
        "evaluation_bank": lock["evaluation_bank"],
        "method": manifest["method"],
        "measurement": manifest["measurement"],
        "inference": manifest["inference"],
        "paper_reference": manifest["paper_reference"],
        "selection_provenance": manifest["selection_provenance"],
        "disclosure": manifest["disclosure"],
        "summary": {
            field: descriptive([float(row[field]) for row in rows])
            for field in fields
        },
        "table2_phase_psnr_db": {
            "mean": statistics.mean(psnr),
            "population_sd": statistics.pstdev(psnr),
            "formatted": f"{statistics.mean(psnr):.2f} +/- {statistics.pstdev(psnr):.2f}",
            "n": 500,
        },
        "failures_below_20_db": sum(value < 20 for value in psnr),
        "rows": rows,
    }
    output = resolve_repo_path(manifest["output_root"])
    write_json(output / "table2_column1_result.json", result)
    md = (
        "# DiffFPR-DDPM — Table 2, column 1\n\n"
        "| Dataset | Images | Mask | L | SNR | Sampler | PSNR (mean ± SD) |\n"
        "|---|---:|---|---:|---:|---|---:|\n"
        f"| FFHQ-256 | 500 | Uniform phase | 1 | 30 dB | Released-code DDPM | "
        f"**{statistics.mean(psnr):.2f} ± {statistics.pstdev(psnr):.2f} dB** |\n\n"
        + manifest["disclosure"]
        + "\n"
    )
    (output / "table2_column1_result.md").write_text(md, encoding="utf-8")
    print(md)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    commands = parser.add_subparsers(dest="stage", required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--write-lock", action="store_true")
    audit.set_defaults(func=audit_action)
    run = commands.add_parser("run")
    run.add_argument("--execute", action="store_true")
    run.add_argument("--python", default=sys.executable)
    run.set_defaults(func=run_action)
    aggregate = commands.add_parser("aggregate")
    aggregate.set_defaults(func=aggregate_action)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
