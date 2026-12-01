#!/usr/bin/env python3
"""Audit, run, and aggregate the frozen released-code DDPM 20x3 evaluation."""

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
    EXPECTED_CHECKPOINT_SHA256,
    bank_hash,
    descriptive,
    diffusion_seed,
    mean_sd,
    nonempty,
    read_json,
    requested_seeds,
    resolve_repo_path,
    selected_paths,
    sha256_file,
    source_paths as base_source_paths,
    summarize_rows,
    validation_paths,
    write_json,
)


DEFAULT_MANIFEST = Path(__file__).with_name("difffpr_cdp_ddpm_20x3_manifest.json")
DEFAULT_LOCK = Path(__file__).with_name("difffpr_cdp_ddpm_20x3_lock.json")
DEFAULT_OUTPUT_DIR = ROOT_DIR / "rebuttal_baselines" / "postprocessed"
EXPECTED_DEVICE_NAME = "NVIDIA GeForce RTX 3090"


def validate_manifest(manifest: dict[str, Any]) -> None:
    expected = {
        ("protocol_id",): "difffpr_cdp_released_ddpm_paired_20x3_v1",
        ("method", "script"): "baselines/B6F_difffpr_cdp.py",
        ("data", "split"): "validation",
        ("data", "evaluation_role"): "paired_final_evaluation_setting_frozen_on_train",
        ("data", "start_index"): 600,
        ("data", "num_samples"): 20,
        ("measurement", "image_size"): 256,
        ("measurement", "num_masks"): 1,
        ("measurement", "mask_design"): "uniform_phase",
        ("measurement", "snr_db"): 30.0,
        ("measurement", "precision"): 32,
        ("measurement", "device"): "cuda",
        ("measurement", "seeds"): [101, 202, 303],
        ("inference", "diffusion_steps"): 1000,
        ("inference", "sampling_mode"): "released_code_ddpm",
        ("inference", "inner_raar_steps"): 1,
        ("inference", "raar_beta"): 0.75,
        ("inference", "diffusion_restarts_per_image"): 1,
        ("inference", "oracle_restart_selection"): False,
        ("selection_provenance", "selection_split"): "train",
        ("selection_provenance", "selection_range"): [0, 5],
        ("selection_provenance", "selection_seed"): 101,
        ("selection_provenance", "selected_candidate"): "DDPM_T1000_R1",
        ("checkpoint", "sha256"): EXPECTED_CHECKPOINT_SHA256,
        ("checkpoint", "frozen"): True,
        ("timing_reference", "required_for_direct_r3_timing_comparison"): EXPECTED_DEVICE_NAME,
    }
    for keys, required in expected.items():
        value: Any = manifest
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if value != required:
            raise ValueError(
                f"Protocol mismatch at {'.'.join(keys)}: "
                f"expected {required!r}, got {value!r}."
            )


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    manifest = read_json(path.resolve())
    validate_manifest(manifest)
    selected_paths(manifest)
    return manifest


def source_paths() -> list[Path]:
    paths = set(base_source_paths())
    paths.update(
        {
            Path(__file__).resolve(),
            Path(__file__).with_name("run_difffpr_cdp_ddpm_20x3.sh").resolve(),
            DEFAULT_MANIFEST.resolve(),
            ROOT_DIR
            / "rebuttal_baselines"
            / "difffpr_cdp_ddpm_tuning_5x1_manifest.json",
            ROOT_DIR
            / "rebuttal_baselines"
            / "run_difffpr_cdp_ddpm_tuning_5x1.py",
        }
    )
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing locked source files: {missing}")
    return sorted(paths)


def current_lock(manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    all_paths = validation_paths(manifest)
    chosen = selected_paths(manifest)
    checkpoint = resolve_repo_path(manifest["checkpoint"]["path"])
    checkpoint_hash = sha256_file(checkpoint) if checkpoint.is_file() else None
    start = int(manifest["data"]["start_index"])
    selection_manifest = resolve_repo_path(
        manifest["selection_provenance"]["manifest"]
    )
    return {
        "schema_version": 1,
        "protocol_id": manifest["protocol_id"],
        "manifest_sha256": sha256_file(manifest_path.resolve()),
        "selection_manifest_sha256": sha256_file(selection_manifest),
        "source_sha256": {
            path.relative_to(ROOT_DIR).as_posix(): sha256_file(path)
            for path in source_paths()
        },
        "validation_bank": {
            "num_images": len(all_paths),
            "sha256": bank_hash(all_paths),
        },
        "evaluation_bank": {
            "range": [start, start + len(chosen)],
            "num_images": len(chosen),
            "relative_paths": [
                path.resolve().relative_to(ROOT_DIR).as_posix() for path in chosen
            ],
            "sha256": bank_hash(chosen),
        },
        "checkpoint": {
            "path": manifest["checkpoint"]["path"],
            "expected_sha256": EXPECTED_CHECKPOINT_SHA256,
            "observed_sha256": checkpoint_hash,
            "matches": checkpoint_hash == EXPECTED_CHECKPOINT_SHA256,
        },
        "selection_provenance": manifest["selection_provenance"],
        "disclosure": manifest["disclosure"],
    }


def require_lock(
    manifest_path: Path, lock_path: Path, manifest: dict[str, Any]
) -> dict[str, Any]:
    if not lock_path.is_file():
        raise FileNotFoundError(
            f"Missing {lock_path}; first run audit --write-lock."
        )
    current = current_lock(manifest_path, manifest)
    if read_json(lock_path) != current:
        raise RuntimeError("DDPM 20x3 protocol, source, checkpoint, or bank changed.")
    if not current["checkpoint"]["matches"]:
        raise RuntimeError("Official DiffFPR checkpoint hash mismatch.")
    return current


def output_root(manifest: dict[str, Any]) -> Path:
    return resolve_repo_path(manifest["output_root"])


def command_for_seed(
    manifest: dict[str, Any], seed: int, python_bin: str
) -> tuple[list[str], Path]:
    data = manifest["data"]
    measurement = manifest["measurement"]
    inference = manifest["inference"]
    save_dir = output_root(manifest) / f"seed_{seed}"
    command = [
        python_bin,
        str(manifest["method"]["script"]),
        "--data-dir", str(data["root"]),
        "--split", str(data["split"]),
        "--start-index", str(data["start_index"]),
        "--max-samples", str(data["num_samples"]),
        "--save-dir", save_dir.relative_to(ROOT_DIR).as_posix(),
        "--checkpoint", str(manifest["checkpoint"]["path"]),
        "--image-size", str(measurement["image_size"]),
        "--num-masks", str(measurement["num_masks"]),
        "--mask-design", str(measurement["mask_design"]),
        "--snr-db", str(measurement["snr_db"]),
        "--precision", str(measurement["precision"]),
        "--device", str(measurement["device"]),
        "--seed", str(seed),
        "--diffusion-steps", str(inference["diffusion_steps"]),
        "--sampling-mode", str(inference["sampling_mode"]),
        "--inner-raar-steps", str(inference["inner_raar_steps"]),
        "--raar-beta", str(inference["raar_beta"]),
        "--eps", str(inference["eps"]),
        "--log-every", str(inference["log_every"]),
        "--no-save-figures",
    ]
    return command, save_dir


def _finite_float(row: dict[str, Any], name: str, path: Path) -> float:
    try:
        value = float(row[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid {name}.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{path}: non-finite {name}.")
    return value


def validate_seed(
    manifest: dict[str, Any], seed: int
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    run_dir = output_root(manifest) / f"seed_{seed}"
    csv_path = run_dir / "per_sample.csv"
    report_path = run_dir / "report.json"
    progress_path = run_dir / "progress.json"
    masks_path = run_dir / "operator_masks.pt"
    for path in (csv_path, report_path, progress_path, masks_path):
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete seed {seed}: missing {path}.")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    report = read_json(report_path)
    progress = read_json(progress_path)
    start = int(manifest["data"]["start_index"])
    expected_indices = list(range(start, start + 20))
    if len(rows) != 20 or [int(row["sample_index"]) for row in rows] != expected_indices:
        raise ValueError(f"{csv_path}: expected ordered validation[600:620].")
    if progress.get("status") != "complete" or progress.get(
        "completed_sample_indices"
    ) != expected_indices:
        raise ValueError(f"{progress_path}: incomplete progress.")
    if report.get("baseline_id") != "B6F":
        raise ValueError(f"{report_path}: wrong baseline ID.")
    experiment = report.get("experiment", {})
    config = report.get("config", {})
    expected_experiment = {
        "split": "validation",
        "num_selected_images": 20,
        "num_masks": 1,
        "mask_design": "uniform_phase",
        "snr_db": 30.0,
        "measurement_seed": seed,
        "diffusion_restarts_per_image": 1,
        "oracle_restart_selection": False,
        "precision": 32,
    }
    for name, required in expected_experiment.items():
        if experiment.get(name) != required:
            raise ValueError(f"{report_path}: experiment.{name} mismatch.")
    expected_config = {
        "image_size": 256,
        "diffusion_steps": 1000,
        "inner_raar_steps": 1,
        "raar_beta": 0.75,
        "sampling_mode": "released_code_ddpm",
        "device": "cuda",
    }
    for name, required in expected_config.items():
        if config.get(name) != required:
            raise ValueError(f"{report_path}: config.{name} mismatch.")
    if report.get("model_provenance", {}).get(
        "checkpoint_sha256"
    ) != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"{report_path}: checkpoint hash mismatch.")
    parsed: list[dict[str, Any]] = []
    for row in rows:
        if str(row.get("failure_type", "")).strip():
            raise ValueError(f"{csv_path}: failed sample {row['sample_index']}.")
        sample_index = int(row["sample_index"])
        exact = {
            "measurement_seed": seed + sample_index,
            "diffusion_seed": diffusion_seed(seed, sample_index),
            "iterations": 1000,
            "denoiser_evaluations": 1000,
            "inner_raar_steps": 1,
            "forward_calls": 1000,
            "adjoint_calls": 1000,
            "operator_evaluations": 2000,
            "prior_calls": 1000,
        }
        for name, required in exact.items():
            if int(row[name]) != required:
                raise ValueError(
                    f"{csv_path}: sample={sample_index}, {name} expected {required}."
                )
        if row.get("sampling_mode") != "released_code_ddpm":
            raise ValueError(f"{csv_path}: wrong sampler.")
        parsed.append(
            {
                "seed": seed,
                "sample_index": sample_index,
                "phase_psnr_db": _finite_float(row, "phase_psnr_db", csv_path),
                "measurement_residual": _finite_float(
                    row, "measurement_residual", csv_path
                ),
                "runtime_sec": _finite_float(row, "runtime_sec", csv_path),
                "peak_memory_mb": _finite_float(row, "peak_memory_mb", csv_path),
                "iterations": 1000,
                "forward_calls": 1000,
                "adjoint_calls": 1000,
                "operator_evaluations": 2000,
                "denoiser_evaluations": 1000,
            }
        )
    hashes = {
        path.name: sha256_file(path)
        for path in (csv_path, report_path, progress_path, masks_path)
    }
    return parsed, hashes, report.get("environment", {})


def hardware_audit(environments: dict[str, dict[str, Any]]) -> dict[str, Any]:
    device_names = {
        str(environment.get("device_name", "unknown"))
        for environment in environments.values()
    }
    consistent = len(device_names) == 1
    observed = next(iter(device_names)) if consistent else sorted(device_names)
    matches = consistent and observed == EXPECTED_DEVICE_NAME
    return {
        "required_device_name": EXPECTED_DEVICE_NAME,
        "observed_device_name": observed,
        "consistent_across_seeds": consistent,
        "directly_comparable_to_r3_timing": matches,
        "policy": (
            "PSNR and operator counts remain usable. Runtime is directly "
            "comparable to R3 only when this flag is true."
        ),
    }


def markdown_report(result: dict[str, Any]) -> str:
    summary = result["summary"]
    hardware = result["hardware_audit"]
    lines = [
        "# DiffFPR-CDP released-code DDPM final paired result",
        "",
        "| Scope | n | PSNR (dB) | Time (s) | Residual | Steps | A/A^H | Denoiser calls | <20 dB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| 20 images × 3 seeds | {summary['phase_psnr_db']['n']} | "
        f"{mean_sd(summary, 'phase_psnr_db', 2)} | "
        f"{mean_sd(summary, 'runtime_sec', 3)} | "
        f"{mean_sd(summary, 'measurement_residual', 4)} | 1000 | 2000 | 1000 | "
        f"{result['failures_below_20_db']}/60 |",
        "",
        f"Hardware: `{hardware['observed_device_name']}`. Directly comparable "
        f"to the R3 RTX 3090 timing: **{hardware['directly_comparable_to_r3_timing']}**.",
        "",
        result["disclosure"],
    ]
    return "\n".join(lines) + "\n"


def audit_action(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    current = current_lock(manifest_path, manifest)
    print(json.dumps(current, indent=2, sort_keys=True))
    if args.write_lock:
        if not current["checkpoint"]["matches"]:
            raise RuntimeError("Cannot lock: official checkpoint is missing or wrong.")
        lock_path = args.lock.resolve()
        if lock_path.is_file() and read_json(lock_path) != current:
            raise RuntimeError(f"Refusing to replace mismatched lock {lock_path}.")
        write_json(lock_path, current)
        print(f"[LOCKED] {lock_path}")


def run_action(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    require_lock(manifest_path, args.lock.resolve(), manifest)
    seeds = requested_seeds(manifest, args.seed)
    jobs = [command_for_seed(manifest, seed, args.python) for seed in seeds]
    for command, save_dir in jobs:
        status = "blocked" if nonempty(save_dir) else "ready"
        print(f"[{status.upper()}] {save_dir.name}")
        print(shlex.join(command))
    if not args.execute:
        print("Preview only. Add --execute to run the frozen DDPM jobs.")
        return
    blocked = [save_dir for _, save_dir in jobs if nonempty(save_dir)]
    if blocked:
        raise FileExistsError(
            "Refusing to overwrite non-empty outputs: "
            + ", ".join(path.as_posix() for path in blocked)
        )
    for command, save_dir in jobs:
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"[START] {save_dir.name}", flush=True)
        subprocess.run(command, cwd=ROOT_DIR, check=True)
        validate_seed(manifest, int(save_dir.name.removeprefix("seed_")))
        print(f"[PASS] {save_dir.name}", flush=True)


def aggregate_action(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    lock = require_lock(manifest_path, args.lock.resolve(), manifest)
    all_rows: list[dict[str, Any]] = []
    artifacts: dict[str, dict[str, str]] = {}
    environments: dict[str, dict[str, Any]] = {}
    seed_summaries: dict[str, Any] = {}
    for seed in manifest["measurement"]["seeds"]:
        rows, hashes, environment = validate_seed(manifest, int(seed))
        all_rows.extend(rows)
        label = f"seed_{seed}"
        artifacts[label] = hashes
        environments[label] = environment
        seed_summaries[label] = summarize_rows(rows)
    if len(all_rows) != 60:
        raise ValueError(f"Expected 60 rows, got {len(all_rows)}.")
    summary_fields = (
        "phase_psnr_db",
        "measurement_residual",
        "runtime_sec",
        "iterations",
        "forward_calls",
        "adjoint_calls",
        "operator_evaluations",
        "denoiser_evaluations",
        "peak_memory_mb",
    )
    summary = {
        name: descriptive([float(row[name]) for row in all_rows])
        for name in summary_fields
    }
    result = {
        "schema_version": 1,
        "protocol_id": manifest["protocol_id"],
        "manifest_sha256": lock["manifest_sha256"],
        "evaluation_bank": lock["evaluation_bank"],
        "method": manifest["method"],
        "measurement": manifest["measurement"],
        "inference": manifest["inference"],
        "selection_provenance": manifest["selection_provenance"],
        "disclosure": manifest["disclosure"],
        "hardware_audit": hardware_audit(environments),
        "summary": summary,
        "seed_summaries": seed_summaries,
        "failures_below_20_db": sum(
            float(row["phase_psnr_db"]) < 20.0 for row in all_rows
        ),
        "artifact_sha256": artifacts,
        "rows": all_rows,
    }
    output_dir = args.output_dir.resolve()
    json_path = output_dir / "difffpr_cdp_ddpm_20x3_values.json"
    md_path = output_dir / "difffpr_cdp_ddpm_20x3_values.md"
    write_json(json_path, result)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown_report(result), encoding="utf-8")
    print(markdown_report(result))
    print(json_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--write-lock", action="store_true")
    audit.set_defaults(func=audit_action)
    run = subparsers.add_parser("run")
    run.add_argument("--execute", action="store_true")
    run.add_argument("--seed", action="append", type=int)
    run.add_argument("--python", default=sys.executable)
    run.set_defaults(func=run_action)
    aggregate = subparsers.add_parser("aggregate")
    aggregate.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    aggregate.set_defaults(func=aggregate_action)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
