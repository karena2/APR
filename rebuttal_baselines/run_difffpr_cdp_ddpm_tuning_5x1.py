#!/usr/bin/env python3
"""Run the final released-code DDPM DiffFPR-CDP sensitivity on train[0:5]."""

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

from rebuttal_baselines.run_difffpr_cdp_tuning_5x1 import (
    EXPECTED_CHECKPOINT_SHA256,
    bank_hash,
    nonempty,
    read_json,
    resolve_repo_path,
    selected_training_paths,
    sha256_file,
    source_paths as base_source_paths,
    write_json,
)


DEFAULT_MANIFEST = Path(__file__).with_name(
    "difffpr_cdp_ddpm_tuning_5x1_manifest.json"
)
DEFAULT_LOCK = Path(__file__).with_name("difffpr_cdp_ddpm_tuning_5x1_lock.json")
EXPECTED_CANDIDATES = (("DDPM_T1000_R1", 1), ("DDPM_T1000_R2", 2))


def validate_manifest(manifest: dict[str, Any]) -> None:
    expected = {
        ("protocol_id",): "difffpr_cdp_released_ddpm_train_tuning_5x1_v1",
        ("method", "script"): "baselines/B6F_difffpr_cdp.py",
        ("data", "split"): "train",
        ("data", "evaluation_role"): "hyperparameter_selection_only_no_holdout_access",
        ("data", "start_index"): 0,
        ("data", "num_samples"): 5,
        ("measurement", "seed"): 101,
        ("measurement", "image_size"): 256,
        ("measurement", "num_masks"): 1,
        ("measurement", "mask_design"): "uniform_phase",
        ("measurement", "snr_db"): 30.0,
        ("fixed_inference", "sampling_mode"): "released_code_ddpm",
        ("fixed_inference", "diffusion_steps"): 1000,
        ("fixed_inference", "raar_beta"): 0.75,
        ("fixed_inference", "diffusion_restarts_per_image"): 1,
        ("fixed_inference", "oracle_restart_selection"): False,
        ("checkpoint", "sha256"): EXPECTED_CHECKPOINT_SHA256,
        ("checkpoint", "frozen"): True,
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
    candidates = tuple(
        (str(candidate.get("id")), int(candidate.get("inner_raar_steps", -1)))
        for candidate in manifest.get("candidates", [])
    )
    if candidates != EXPECTED_CANDIDATES:
        raise ValueError(
            f"DDPM candidate grid changed: expected {EXPECTED_CANDIDATES}, "
            f"got {candidates}."
        )


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    manifest = read_json(path.resolve())
    validate_manifest(manifest)
    selected_training_paths(manifest)
    return manifest


def source_paths() -> list[Path]:
    paths = set(base_source_paths())
    paths.update(
        {
            Path(__file__).resolve(),
            Path(__file__).with_name(
                "run_difffpr_cdp_ddpm_tuning_5x1.sh"
            ).resolve(),
            DEFAULT_MANIFEST.resolve(),
        }
    )
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing protocol sources: {missing}")
    return sorted(paths)


def current_lock(manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    paths = selected_training_paths(manifest)
    checkpoint = resolve_repo_path(manifest["checkpoint"]["path"])
    checkpoint_hash = sha256_file(checkpoint) if checkpoint.is_file() else None
    return {
        "schema_version": 1,
        "protocol_id": manifest["protocol_id"],
        "manifest_sha256": sha256_file(manifest_path.resolve()),
        "source_sha256": {
            path.relative_to(ROOT_DIR).as_posix(): sha256_file(path)
            for path in source_paths()
        },
        "selection_bank": {
            "split": "train",
            "range": [0, 5],
            "relative_paths": [
                path.resolve().relative_to(ROOT_DIR).as_posix() for path in paths
            ],
            "sha256": bank_hash(paths),
        },
        "checkpoint": {
            "path": manifest["checkpoint"]["path"],
            "expected_sha256": EXPECTED_CHECKPOINT_SHA256,
            "observed_sha256": checkpoint_hash,
            "matches": checkpoint_hash == EXPECTED_CHECKPOINT_SHA256,
        },
        "candidate_grid": [dict(candidate) for candidate in manifest["candidates"]],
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
        raise RuntimeError("DDPM tuning sources, data, checkpoint, or manifest changed.")
    if not current["checkpoint"]["matches"]:
        raise RuntimeError("Official DiffFPR checkpoint hash mismatch.")
    return current


def output_root(manifest: dict[str, Any]) -> Path:
    return resolve_repo_path(manifest["output_root"])


def candidate_dir(manifest: dict[str, Any], candidate: dict[str, Any]) -> Path:
    return output_root(manifest) / str(candidate["id"])


def command_for_candidate(
    manifest: dict[str, Any], candidate: dict[str, Any], python_bin: str
) -> list[str]:
    data = manifest["data"]
    measurement = manifest["measurement"]
    fixed = manifest["fixed_inference"]
    return [
        python_bin,
        str(manifest["method"]["script"]),
        "--data-dir", str(data["root"]),
        "--split", "train",
        "--start-index", str(data["start_index"]),
        "--max-samples", str(data["num_samples"]),
        "--save-dir",
        candidate_dir(manifest, candidate).relative_to(ROOT_DIR).as_posix(),
        "--checkpoint", str(manifest["checkpoint"]["path"]),
        "--image-size", str(measurement["image_size"]),
        "--num-masks", str(measurement["num_masks"]),
        "--mask-design", str(measurement["mask_design"]),
        "--snr-db", str(measurement["snr_db"]),
        "--precision", str(measurement["precision"]),
        "--device", str(measurement["device"]),
        "--seed", str(measurement["seed"]),
        "--diffusion-steps", str(fixed["diffusion_steps"]),
        "--inner-raar-steps", str(candidate["inner_raar_steps"]),
        "--sampling-mode", str(fixed["sampling_mode"]),
        "--raar-beta", str(fixed["raar_beta"]),
        "--eps", str(fixed["eps"]),
        "--log-every", str(fixed["log_every"]),
        "--no-save-figures",
    ]


def parse_candidate(
    manifest: dict[str, Any], candidate: dict[str, Any]
) -> list[dict[str, float | int]]:
    run_dir = candidate_dir(manifest, candidate)
    required = [
        run_dir / "per_sample.csv",
        run_dir / "report.json",
        run_dir / "progress.json",
        run_dir / "operator_masks.pt",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete {candidate['id']}: missing {path}.")
    with required[0].open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    report = read_json(required[1])
    progress = read_json(required[2])
    if len(rows) != 5 or [int(row["sample_index"]) for row in rows] != list(range(5)):
        raise ValueError(f"{required[0]}: expected ordered train indices 0..4.")
    if progress.get("status") != "complete" or progress.get(
        "completed_sample_indices"
    ) != list(range(5)):
        raise ValueError(f"{required[2]}: incomplete progress.")
    config = report.get("config", {})
    experiment = report.get("experiment", {})
    if experiment.get("split") != "train" or experiment.get(
        "measurement_seed"
    ) != 101:
        raise ValueError(f"{required[1]}: wrong split or seed.")
    expected_config = {
        "diffusion_steps": 1000,
        "inner_raar_steps": int(candidate["inner_raar_steps"]),
        "sampling_mode": "released_code_ddpm",
        "raar_beta": 0.75,
    }
    for name, required_value in expected_config.items():
        if config.get(name) != required_value:
            raise ValueError(
                f"{required[1]}: config.{name} expected {required_value!r}."
            )
    if report.get("model_provenance", {}).get(
        "checkpoint_sha256"
    ) != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"{required[1]}: checkpoint hash mismatch.")
    inner = int(candidate["inner_raar_steps"])
    expected_counts = {
        "iterations": 1000,
        "denoiser_evaluations": 1000,
        "prior_calls": 1000,
        "inner_raar_steps": inner,
        "forward_calls": 1000 * inner,
        "adjoint_calls": 1000 * inner,
        "operator_evaluations": 2000 * inner,
    }
    parsed: list[dict[str, float | int]] = []
    for row in rows:
        if str(row.get("failure_type", "")).strip():
            raise ValueError(f"{required[0]}: failed sample {row['sample_index']}.")
        metrics = {
            "sample_index": int(row["sample_index"]),
            "phase_psnr_db": float(row["phase_psnr_db"]),
            "runtime_sec": float(row["runtime_sec"]),
            "peak_memory_mb": float(row["peak_memory_mb"]),
        }
        if not all(
            math.isfinite(float(value))
            for name, value in metrics.items()
            if name != "sample_index"
        ):
            raise ValueError(f"{required[0]}: non-finite metric.")
        for name, required_value in expected_counts.items():
            if int(row[name]) != required_value:
                raise ValueError(
                    f"{required[0]}: {name} expected {required_value}, got {row[name]}."
                )
        parsed.append({**metrics, **expected_counts})
    return parsed


def summarize(candidate: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    psnr = [float(row["phase_psnr_db"]) for row in rows]
    runtime = [float(row["runtime_sec"]) for row in rows]
    inner = int(candidate["inner_raar_steps"])
    return {
        "candidate_id": str(candidate["id"]),
        "sampling_mode": "released_code_ddpm",
        "diffusion_steps": 1000,
        "inner_raar_steps": inner,
        "n": 5,
        "mean_phase_psnr_db": statistics.mean(psnr),
        "sample_sd_phase_psnr_db": statistics.stdev(psnr),
        "median_phase_psnr_db": statistics.median(psnr),
        "reconstructions_below_20_db": sum(value < 20.0 for value in psnr),
        "mean_runtime_sec": statistics.mean(runtime),
        "sample_sd_runtime_sec": statistics.stdev(runtime),
        "operator_evaluations_per_image": 2000 * inner,
        "denoiser_evaluations_per_image": 1000,
        "rows": rows,
    }


def selection_key(summary: dict[str, Any]) -> tuple[float, int, int, str]:
    return (
        -float(summary["mean_phase_psnr_db"]),
        int(summary["reconstructions_below_20_db"]),
        int(summary["operator_evaluations_per_image"]),
        str(summary["candidate_id"]),
    )


def markdown_result(result: dict[str, Any]) -> str:
    lines = [
        "# DiffFPR-CDP released-code DDPM sensitivity (5 train × 1 seed)",
        "",
        "| Rank | Candidate | Inner RAAR | PSNR (mean ± SD) | Median | <20 dB | Time (mean ± SD, s) | A/A^H |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(result["ranking"], start=1):
        lines.append(
            f"| {rank} | {row['candidate_id']} | {row['inner_raar_steps']} | "
            f"{row['mean_phase_psnr_db']:.2f} ± {row['sample_sd_phase_psnr_db']:.2f} | "
            f"{row['median_phase_psnr_db']:.2f} | "
            f"{row['reconstructions_below_20_db']}/5 | "
            f"{row['mean_runtime_sec']:.3f} ± {row['sample_sd_runtime_sec']:.3f} | "
            f"{row['operator_evaluations_per_image']} |"
        )
    lines.extend(
        [
            "",
            f"Selected on train only: **{result['winner']['candidate_id']}**.",
            "",
            "The released-code DDPM mode is an explicitly labelled sensitivity: "
            "the paper describes DDIM, while the official released script uses DDPM.",
        ]
    )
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
    jobs = [
        (candidate, command_for_candidate(manifest, candidate, args.python))
        for candidate in manifest["candidates"]
    ]
    for candidate, command in jobs:
        status = "blocked" if nonempty(candidate_dir(manifest, candidate)) else "ready"
        print(f"[{status.upper()}] {candidate['id']}")
        print(shlex.join(command))
    if not args.execute:
        print("Preview only. Add --execute to run the two frozen DDPM jobs.")
        return
    blocked = [
        candidate_dir(manifest, candidate)
        for candidate, _ in jobs
        if nonempty(candidate_dir(manifest, candidate))
    ]
    if blocked:
        raise FileExistsError(
            "Refusing to overwrite non-empty outputs: "
            + ", ".join(path.as_posix() for path in blocked)
        )
    for candidate, command in jobs:
        save_dir = candidate_dir(manifest, candidate)
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"[START] {candidate['id']}", flush=True)
        subprocess.run(command, cwd=ROOT_DIR, check=True)
        parse_candidate(manifest, candidate)
        print(f"[PASS] {candidate['id']}", flush=True)


def select_action(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    lock = require_lock(manifest_path, args.lock.resolve(), manifest)
    summaries = [
        summarize(candidate, parse_candidate(manifest, candidate))
        for candidate in manifest["candidates"]
    ]
    ranking = sorted(summaries, key=selection_key)
    result = {
        "schema_version": 1,
        "protocol_id": manifest["protocol_id"],
        "manifest_sha256": lock["manifest_sha256"],
        "selection_bank": lock["selection_bank"],
        "seed": 101,
        "selection_rule": manifest["selection"],
        "winner": ranking[0],
        "ranking": ranking,
    }
    root = output_root(manifest)
    write_json(root / "selection.json", result)
    (root / "selection.md").write_text(markdown_result(result), encoding="utf-8")
    print(markdown_result(result))
    print(f"[SELECTED] {ranking[0]['candidate_id']}")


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
    run.add_argument("--python", default=sys.executable)
    run.set_defaults(func=run_action)
    select = subparsers.add_parser("select")
    select.set_defaults(func=select_action)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
