#!/usr/bin/env python3
"""Audit, execute, and select the DiffFPR-CDP paper-backed 5x1 grid.

This protocol uses five FFHQ training images and one fixed measurement/diffusion
seed. It never reads the validation holdout. Existing outputs are not replaced.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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

from baselines.common import list_images


DEFAULT_MANIFEST = Path(__file__).with_name(
    "difffpr_cdp_tuning_5x1_manifest.json"
)
DEFAULT_LOCK = Path(__file__).with_name("difffpr_cdp_tuning_5x1_lock.json")
EXPECTED_CHECKPOINT_SHA256 = (
    "81d535743156ec6be34d8668e6920da94f0614074d7793a16c8fa9e306237faa"
)
EXPECTED_CANDIDATES = (
    ("T500_R1", 500, 1),
    ("T500_R2", 500, 2),
    ("T500_R4", 500, 4),
    ("T1000_R1", 1000, 1),
)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT_DIR / path).resolve()


def validate_manifest(manifest: dict[str, Any]) -> None:
    expected = {
        ("protocol_id",): "difffpr_cdp_train_tuning_5x1_v1",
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
        ("fixed_inference", "sampling_mode"): "paper_ddim",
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
    observed_candidates = tuple(
        (
            str(candidate.get("id")),
            int(candidate.get("diffusion_steps", -1)),
            int(candidate.get("inner_raar_steps", -1)),
        )
        for candidate in manifest.get("candidates", [])
    )
    if observed_candidates != EXPECTED_CANDIDATES:
        raise ValueError(
            f"Candidate grid changed: expected {EXPECTED_CANDIDATES}, "
            f"got {observed_candidates}."
        )


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = read_json(path.resolve())
    validate_manifest(manifest)
    return manifest


def selected_training_paths(manifest: dict[str, Any]) -> list[Path]:
    data = manifest["data"]
    if data["split"] != "train":
        raise ValueError("Tuning is restricted to the train split.")
    paths = list_images(resolve_repo_path(data["root"]), "train")
    start = int(data["start_index"])
    count = int(data["num_samples"])
    selected = paths[start : start + count]
    if len(selected) != count:
        raise ValueError(f"Cannot select train[{start}:{start + count}].")
    if any("validation" in path.parts for path in selected):
        raise RuntimeError("Holdout leakage: a validation path entered tuning.")
    return selected


def bank_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        label = path.resolve().relative_to(ROOT_DIR).as_posix()
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def source_paths() -> list[Path]:
    paths = {
        Path(__file__).resolve(),
        Path(__file__).with_name("run_difffpr_cdp_tuning_5x1.sh").resolve(),
        DEFAULT_MANIFEST.resolve(),
        ROOT_DIR / "baselines" / "B6F_difffpr_cdp.py",
        ROOT_DIR / "baselines" / "common.py",
        ROOT_DIR / "core" / "operator_cdp.py",
        ROOT_DIR / "utils" / "baseline_instrumentation.py",
        ROOT_DIR / "utils" / "metrics.py",
    }
    paths.update(
        (ROOT_DIR / "blocks" / "reconstructors" / "difffpr_cdp").rglob("*.py")
    )
    paths.update((ROOT_DIR / "blocks" / "difffpr_guided_diffusion").rglob("*.py"))
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing protocol sources: {missing}")
    return sorted(paths)


def current_lock(manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    training_paths = selected_training_paths(manifest)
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
                path.resolve().relative_to(ROOT_DIR).as_posix()
                for path in training_paths
            ],
            "sha256": bank_hash(training_paths),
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
            f"Missing {lock_path}; first run the audit stage with --write-lock."
        )
    saved = read_json(lock_path)
    current = current_lock(manifest_path, manifest)
    if saved != current:
        raise RuntimeError("Tuning manifest, data, checkpoint, or source lock changed.")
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
    save_dir = candidate_dir(manifest, candidate)
    return [
        python_bin,
        str(manifest["method"]["script"]),
        "--data-dir", str(data["root"]),
        "--split", "train",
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
        "--seed", str(measurement["seed"]),
        "--diffusion-steps", str(candidate["diffusion_steps"]),
        "--inner-raar-steps", str(candidate["inner_raar_steps"]),
        "--sampling-mode", str(fixed["sampling_mode"]),
        "--raar-beta", str(fixed["raar_beta"]),
        "--eps", str(fixed["eps"]),
        "--log-every", str(fixed["log_every"]),
        "--no-save-figures",
    ]


def nonempty(path: Path) -> bool:
    return path.exists() and (
        not path.is_dir() or next(path.iterdir(), None) is not None
    )


def parse_candidate_rows(
    manifest: dict[str, Any], candidate: dict[str, Any]
) -> list[dict[str, Any]]:
    run_dir = candidate_dir(manifest, candidate)
    csv_path = run_dir / "per_sample.csv"
    report_path = run_dir / "report.json"
    progress_path = run_dir / "progress.json"
    masks_path = run_dir / "operator_masks.pt"
    for path in (csv_path, report_path, progress_path, masks_path):
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete {candidate['id']}: missing {path}.")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    report = read_json(report_path)
    progress = read_json(progress_path)
    expected_indices = list(range(5))
    if len(rows) != 5:
        raise ValueError(f"{csv_path}: expected 5 rows, got {len(rows)}.")
    if [int(row["sample_index"]) for row in rows] != expected_indices:
        raise ValueError(f"{csv_path}: expected ordered train indices 0..4.")
    if progress.get("status") != "complete" or progress.get(
        "completed_sample_indices"
    ) != expected_indices:
        raise ValueError(f"{progress_path}: incomplete or inconsistent progress.")
    experiment = report.get("experiment", {})
    config = report.get("config", {})
    if experiment.get("split") != "train":
        raise ValueError(f"{report_path}: tuning must use the train split.")
    if experiment.get("measurement_seed") != 101:
        raise ValueError(f"{report_path}: expected seed 101.")
    expected_config = {
        "diffusion_steps": int(candidate["diffusion_steps"]),
        "inner_raar_steps": int(candidate["inner_raar_steps"]),
        "sampling_mode": "paper_ddim",
        "raar_beta": 0.75,
    }
    for name, required in expected_config.items():
        if config.get(name) != required:
            raise ValueError(
                f"{report_path}: config.{name} expected {required!r}, "
                f"got {config.get(name)!r}."
            )
    provenance = report.get("model_provenance", {})
    if provenance.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"{report_path}: checkpoint hash mismatch.")
    expected_forward = int(candidate["diffusion_steps"]) * int(
        candidate["inner_raar_steps"]
    )
    parsed: list[dict[str, Any]] = []
    for row in rows:
        if str(row.get("failure_type", "")).strip():
            raise ValueError(
                f"{csv_path}: sample {row['sample_index']} failed: "
                f"{row.get('failure_reason', '')}"
            )
        numeric = {
            "phase_psnr_db": float(row["phase_psnr_db"]),
            "runtime_sec": float(row["runtime_sec"]),
            "peak_memory_mb": float(row["peak_memory_mb"]),
        }
        if not all(math.isfinite(value) for value in numeric.values()):
            raise ValueError(f"{csv_path}: non-finite metric.")
        expected_counts = {
            "iterations": int(candidate["diffusion_steps"]),
            "denoiser_evaluations": int(candidate["diffusion_steps"]),
            "prior_calls": int(candidate["diffusion_steps"]),
            "inner_raar_steps": int(candidate["inner_raar_steps"]),
            "forward_calls": expected_forward,
            "adjoint_calls": expected_forward,
            "operator_evaluations": 2 * expected_forward,
        }
        for name, required in expected_counts.items():
            if int(row[name]) != required:
                raise ValueError(
                    f"{csv_path}: {name} expected {required}, got {row[name]}."
                )
        parsed.append(
            {
                "sample_index": int(row["sample_index"]),
                **numeric,
                **expected_counts,
            }
        )
    return parsed


def summarize_candidate(
    candidate: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    psnr = [float(row["phase_psnr_db"]) for row in rows]
    runtime = [float(row["runtime_sec"]) for row in rows]
    return {
        "candidate_id": str(candidate["id"]),
        "diffusion_steps": int(candidate["diffusion_steps"]),
        "inner_raar_steps": int(candidate["inner_raar_steps"]),
        "n": len(rows),
        "mean_phase_psnr_db": statistics.mean(psnr),
        "sample_sd_phase_psnr_db": statistics.stdev(psnr),
        "median_phase_psnr_db": statistics.median(psnr),
        "reconstructions_below_20_db": sum(value < 20.0 for value in psnr),
        "mean_runtime_sec": statistics.mean(runtime),
        "sample_sd_runtime_sec": statistics.stdev(runtime),
        "operator_evaluations_per_image": int(rows[0]["operator_evaluations"]),
        "denoiser_evaluations_per_image": int(rows[0]["denoiser_evaluations"]),
        "rows": rows,
    }


def selection_key(summary: dict[str, Any]) -> tuple[float, int, int, int, str]:
    return (
        -float(summary["mean_phase_psnr_db"]),
        int(summary["reconstructions_below_20_db"]),
        int(summary["operator_evaluations_per_image"]),
        int(summary["denoiser_evaluations_per_image"]),
        str(summary["candidate_id"]),
    )


def markdown_result(result: dict[str, Any]) -> str:
    lines = [
        "# DiffFPR-CDP hyperparameter selection (5 training images × 1 seed)",
        "",
        "| Rank | Candidate | T | Inner RAAR | PSNR (mean ± SD) | Median | <20 dB | Time (mean ± SD, s) | A/A^H | Denoiser calls |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, summary in enumerate(result["ranking"], start=1):
        lines.append(
            f"| {rank} | {summary['candidate_id']} | "
            f"{summary['diffusion_steps']} | {summary['inner_raar_steps']} | "
            f"{summary['mean_phase_psnr_db']:.2f} ± "
            f"{summary['sample_sd_phase_psnr_db']:.2f} | "
            f"{summary['median_phase_psnr_db']:.2f} | "
            f"{summary['reconstructions_below_20_db']}/5 | "
            f"{summary['mean_runtime_sec']:.3f} ± "
            f"{summary['sample_sd_runtime_sec']:.3f} | "
            f"{summary['operator_evaluations_per_image']} | "
            f"{summary['denoiser_evaluations_per_image']} |"
        )
    winner = result["winner"]
    lines.extend(
        [
            "",
            f"Selected globally on train only: **{winner['candidate_id']}** "
            f"(T={winner['diffusion_steps']}, inner RAAR="
            f"{winner['inner_raar_steps']}).",
            "",
            "This selection used seed 101 only. It is a fixed global setting, "
            "not a per-image oracle, and no validation/holdout image was read.",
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
        save_dir = candidate_dir(manifest, candidate)
        status = "blocked" if nonempty(save_dir) else "ready"
        print(f"[{status.upper()}] {candidate['id']}")
        print(shlex.join(command))
    if not args.execute:
        print("Preview only. Add --execute to run the four frozen jobs.")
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
        parse_candidate_rows(manifest, candidate)
        print(f"[PASS] {candidate['id']}", flush=True)


def select_action(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    lock = require_lock(manifest_path, args.lock.resolve(), manifest)
    summaries = [
        summarize_candidate(candidate, parse_candidate_rows(manifest, candidate))
        for candidate in manifest["candidates"]
    ]
    ranking = sorted(summaries, key=selection_key)
    result = {
        "schema_version": 1,
        "protocol_id": manifest["protocol_id"],
        "manifest_sha256": lock["manifest_sha256"],
        "selection_bank": lock["selection_bank"],
        "seed": manifest["measurement"]["seed"],
        "selection_rule": manifest["selection"],
        "winner": ranking[0],
        "ranking": ranking,
    }
    root = output_root(manifest)
    json_path = root / "selection.json"
    md_path = root / "selection.md"
    write_json(json_path, result)
    md_path.write_text(markdown_result(result), encoding="utf-8")
    print(markdown_result(result))
    print(f"[SELECTED] {ranking[0]['candidate_id']}")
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
