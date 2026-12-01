#!/usr/bin/env python3
"""Freeze, execute, and aggregate the confirmatory DiffFPR-CDP 20x3 run.

The ``run`` stage is a command preview unless ``--execute`` is supplied.
Existing non-empty run directories are never overwritten.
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
from typing import Any, Iterable


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines.common import list_images


DEFAULT_MANIFEST = Path(__file__).with_name("difffpr_cdp_20x3_manifest.json")
DEFAULT_LOCK = Path(__file__).with_name("difffpr_cdp_20x3_lock.json")
DEFAULT_OUTPUT_DIR = ROOT_DIR / "rebuttal_baselines" / "postprocessed"
EXPECTED_CHECKPOINT_SHA256 = (
    "81d535743156ec6be34d8668e6920da94f0614074d7793a16c8fa9e306237faa"
)
EXPECTED_DISCLOSURE = (
    "The frozen pretrained diffusion prior/checkpoint is the official external "
    "DiffFPR FFHQ checkpoint. No local training, fine-tuning, or hyperparameter "
    "tuning was performed. The upstream training protocol documents training "
    "on the 49,000-image FFHQ training split while holding out the 1,000-image "
    "validation split used here, so the splits are documented as disjoint; "
    "however, upstream does not provide its training-image manifest or hashes, "
    "and image-level disjointness could not be independently or cryptographically "
    "verified. Each image/seed uses one prescribed trajectory; no oracle "
    "restarts or ground-truth-based trajectory selection are used."
)
EXPECTED_UPSTREAM_REPOSITORY = "https://github.com/Chilie/DiffFPR"
EXPECTED_UPSTREAM_COMMIT = "a45ffe58f18fed8a63d3446600424e2b08733524"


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


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    manifest = read_json(path.resolve())
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Reject accidental drift from the reviewer-facing frozen protocol."""

    if manifest.get("protocol_id") != "difffpr_cdp_holdout_20x3_v1":
        raise ValueError("Unexpected DiffFPR-CDP confirmatory protocol ID.")
    expected = {
        ("data", "split"): "validation",
        ("data", "evaluation_role"): "confirmatory_holdout_no_selection_or_tuning",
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
        ("inference", "sampling_mode"): "paper_ddim",
        ("inference", "inner_raar_steps"): 1,
        ("inference", "raar_beta"): 0.75,
        ("inference", "diffusion_restarts_per_image"): 1,
        ("inference", "oracle_restart_selection"): False,
        ("inference", "local_training_images"): 0,
        ("inference", "local_validation_images_for_tuning"): 0,
        ("inference", "local_hyperparameter_tuning"): False,
        ("checkpoint", "sha256"): EXPECTED_CHECKPOINT_SHA256,
        ("checkpoint", "frozen"): True,
        ("upstream", "repository"): EXPECTED_UPSTREAM_REPOSITORY,
        ("upstream", "commit"): EXPECTED_UPSTREAM_COMMIT,
        ("training_provenance", "reported_training_split_images"): 49000,
        ("training_provenance", "reported_validation_split_images"): 1000,
        ("training_provenance", "evaluation_validation_range"): [600, 620],
        ("training_provenance", "reported_split_disjoint"): True,
        (
            "training_provenance",
            "upstream_training_manifest_or_image_hashes_available",
        ): False,
        (
            "training_provenance",
            "independently_cryptographically_verified",
        ): False,
    }
    for keys, required in expected.items():
        section, name = keys
        observed = manifest.get(section, {}).get(name)
        if observed != required:
            raise ValueError(
                f"Frozen protocol mismatch at {section}.{name}: "
                f"expected {required!r}, got {observed!r}."
            )
    if manifest.get("disclosure") != EXPECTED_DISCLOSURE:
        raise ValueError("The required external-checkpoint disclosure changed.")
    if manifest.get("method", {}).get("script") != "baselines/B6F_difffpr_cdp.py":
        raise ValueError("The frozen protocol must invoke B6F_difffpr_cdp.py.")


def validation_paths(manifest: dict[str, Any]) -> list[Path]:
    return list_images(
        resolve_repo_path(manifest["data"]["root"]),
        str(manifest["data"]["split"]),
    )


def selected_paths(manifest: dict[str, Any]) -> list[Path]:
    paths = validation_paths(manifest)
    start = int(manifest["data"]["start_index"])
    count = int(manifest["data"]["num_samples"])
    selected = paths[start : start + count]
    if len(selected) != count:
        raise ValueError(
            f"Validation bank has {len(paths)} images; cannot select "
            f"validation[{start}:{start + count}]."
        )
    return selected


def bank_hash(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        resolved = path.resolve()
        try:
            label = resolved.relative_to(ROOT_DIR).as_posix()
        except ValueError:
            label = resolved.as_posix()
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(resolved).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def source_paths() -> list[Path]:
    """Return every local source that can change this confirmatory result."""

    explicit = {
        ROOT_DIR / "rebuttal_baselines" / "run_difffpr_cdp_20x3.py",
        ROOT_DIR / "rebuttal_baselines" / "run_difffpr_cdp_20x3.sh",
        ROOT_DIR / "baselines" / "B6F_difffpr_cdp.py",
        ROOT_DIR / "baselines" / "common.py",
        ROOT_DIR / "blocks" / "reconstructors" / "__init__.py",
        ROOT_DIR / "blocks" / "reconstructors" / "base.py",
        ROOT_DIR / "blocks" / "solvers" / "common.py",
        ROOT_DIR / "core" / "operator_cdp.py",
        ROOT_DIR / "core" / "registry.py",
        ROOT_DIR / "utils" / "baseline_instrumentation.py",
        ROOT_DIR / "utils" / "common.py",
        ROOT_DIR / "utils" / "io.py",
        ROOT_DIR / "utils" / "metrics.py",
    }
    for directory in (
        ROOT_DIR / "blocks" / "reconstructors" / "difffpr_cdp",
        ROOT_DIR / "blocks" / "difffpr_guided_diffusion",
    ):
        explicit.update(directory.rglob("*.py"))
    missing = sorted(path for path in explicit if not path.is_file())
    if missing:
        raise FileNotFoundError(f"Missing locked source files: {missing}")
    return sorted(explicit)


def provenance_lock(
    manifest_path: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    all_paths = validation_paths(manifest)
    chosen = selected_paths(manifest)
    checkpoint = resolve_repo_path(manifest["checkpoint"]["path"])
    observed_checkpoint_hash = sha256_file(checkpoint) if checkpoint.is_file() else None
    sources = {
        path.relative_to(ROOT_DIR).as_posix(): sha256_file(path)
        for path in source_paths()
    }
    start = int(manifest["data"]["start_index"])
    return {
        "schema_version": 1,
        "protocol_id": manifest["protocol_id"],
        "manifest_path": manifest_path.resolve().relative_to(ROOT_DIR).as_posix(),
        "manifest_sha256": sha256_file(manifest_path.resolve()),
        "source_sha256": sources,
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
            "path": checkpoint.relative_to(ROOT_DIR).as_posix(),
            "exists": checkpoint.is_file(),
            "expected_sha256": manifest["checkpoint"]["sha256"],
            "observed_sha256": observed_checkpoint_hash,
            "matches": observed_checkpoint_hash == manifest["checkpoint"]["sha256"],
        },
        "upstream": manifest["upstream"],
        "training_provenance": manifest["training_provenance"],
        "disclosure": manifest["disclosure"],
    }


def require_lock(
    manifest_path: Path,
    lock_path: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    if not lock_path.is_file():
        raise FileNotFoundError(
            f"Missing acceptance lock {lock_path}. First run: "
            "python rebuttal_baselines/run_difffpr_cdp_20x3.py "
            "audit --write-lock"
        )
    saved = read_json(lock_path)
    current = provenance_lock(manifest_path, manifest)
    if saved != current:
        raise RuntimeError(
            "DiffFPR-CDP protocol, sources, checkpoint, or image bank changed "
            "after the acceptance lock was written. Audit the change and write "
            "a new lock before running."
        )
    if not current["checkpoint"]["matches"]:
        raise RuntimeError("The official DiffFPR FFHQ checkpoint hash does not match.")
    return current


def output_root(manifest: dict[str, Any]) -> Path:
    return resolve_repo_path(manifest["output_root"])


def command_for_seed(
    manifest: dict[str, Any],
    seed: int,
    python_bin: str,
) -> tuple[list[str], Path]:
    data = manifest["data"]
    measurement = manifest["measurement"]
    inference = manifest["inference"]
    save_dir = output_root(manifest) / f"seed_{seed}"
    command = [
        python_bin,
        str(manifest["method"]["script"]),
        "--data-dir",
        str(data["root"]),
        "--split",
        str(data["split"]),
        "--start-index",
        str(data["start_index"]),
        "--max-samples",
        str(data["num_samples"]),
        "--save-dir",
        save_dir.relative_to(ROOT_DIR).as_posix(),
        "--checkpoint",
        str(manifest["checkpoint"]["path"]),
        "--image-size",
        str(measurement["image_size"]),
        "--num-masks",
        str(measurement["num_masks"]),
        "--mask-design",
        str(measurement["mask_design"]),
        "--snr-db",
        str(measurement["snr_db"]),
        "--precision",
        str(measurement["precision"]),
        "--device",
        str(measurement["device"]),
        "--seed",
        str(seed),
        "--diffusion-steps",
        str(inference["diffusion_steps"]),
        "--sampling-mode",
        str(inference["sampling_mode"]),
        "--inner-raar-steps",
        str(inference["inner_raar_steps"]),
        "--raar-beta",
        str(inference["raar_beta"]),
        "--eps",
        str(inference["eps"]),
        "--log-every",
        str(inference["log_every"]),
        "--no-save-figures",
    ]
    return command, save_dir


def requested_seeds(manifest: dict[str, Any], values: list[int] | None) -> list[int]:
    frozen = [int(seed) for seed in manifest["measurement"]["seeds"]]
    if not values:
        return frozen
    if len(values) != len(set(values)):
        raise ValueError("A seed was requested more than once.")
    invalid = sorted(set(values) - set(frozen))
    if invalid:
        raise ValueError(f"Seeds outside the frozen protocol: {invalid}")
    return [seed for seed in frozen if seed in values]


def nonempty(path: Path) -> bool:
    return path.exists() and (not path.is_dir() or next(path.iterdir(), None) is not None)


def diffusion_seed(base_seed: int, sample_index: int) -> int:
    return int(
        (1_000_003 * int(base_seed) + 10_000_019 * int(sample_index) + 97)
        % (2**63 - 1)
    )


def _int(row: dict[str, Any], name: str, source: Path) -> int:
    try:
        return int(row[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{source}: invalid {name!r}.") from exc


def _float(row: dict[str, Any], name: str, source: Path) -> float:
    try:
        value = float(row[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{source}: invalid {name!r}.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{source}: non-finite {name!r}.")
    return value


def validate_completed_seed(
    manifest: dict[str, Any],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    run_dir = output_root(manifest) / f"seed_{seed}"
    csv_path = run_dir / "per_sample.csv"
    report_path = run_dir / "report.json"
    progress_path = run_dir / "progress.json"
    masks_path = run_dir / "operator_masks.pt"
    for path in (csv_path, report_path, progress_path, masks_path):
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete seed {seed}: missing {path}.")

    report = read_json(report_path)
    progress = read_json(progress_path)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected_paths = selected_paths(manifest)
    expected_indices = list(
        range(
            int(manifest["data"]["start_index"]),
            int(manifest["data"]["start_index"])
            + int(manifest["data"]["num_samples"]),
        )
    )
    if len(rows) != len(expected_indices):
        raise ValueError(
            f"{csv_path}: expected {len(expected_indices)} rows, got {len(rows)}."
        )
    observed_indices = [_int(row, "sample_index", csv_path) for row in rows]
    if observed_indices != expected_indices:
        raise ValueError(
            f"{csv_path}: rows must be ordered exactly as validation"
            f"[{expected_indices[0]}:{expected_indices[-1] + 1}]."
        )
    if progress.get("status") != "complete" or progress.get(
        "completed_sample_indices"
    ) != expected_indices:
        raise ValueError(f"{progress_path}: completion record is inconsistent.")

    data = manifest["data"]
    measurement = manifest["measurement"]
    inference = manifest["inference"]
    experiment = report.get("experiment", {})
    config = report.get("config", {})
    provenance = report.get("model_provenance", {})
    expected_report_fields = {
        "baseline_id": "B6F",
        "baseline_name": "difffpr_cdp_adaptation",
    }
    for key, required in expected_report_fields.items():
        if report.get(key) != required:
            raise ValueError(f"{report_path}: {key} != {required!r}.")
    report_rows = report.get("rows")
    if not isinstance(report_rows, list) or len(report_rows) != len(expected_indices):
        raise ValueError(
            f"{report_path}: report.rows must contain exactly "
            f"{len(expected_indices)} rows."
        )
    report_indices = [_int(row, "sample_index", report_path) for row in report_rows]
    if report_indices != expected_indices:
        raise ValueError(f"{report_path}: report.rows indices are inconsistent.")
    if any(str(row.get("failure_type", "")).strip() for row in report_rows):
        raise ValueError(f"{report_path}: report.rows contains a failed sample.")
    summary = report.get("summary", {})
    if (
        summary.get("num_samples") != len(expected_indices)
        or summary.get("num_successes") != len(expected_indices)
        or summary.get("num_failures") != 0
    ):
        raise ValueError(f"{report_path}: report.summary completion counts disagree.")
    expected_experiment = {
        "split": data["split"],
        "num_selected_images": data["num_samples"],
        "num_masks": measurement["num_masks"],
        "mask_design": measurement["mask_design"],
        "snr_db": measurement["snr_db"],
        "measurement_seed": seed,
        "diffusion_restarts_per_image": 1,
        "oracle_restart_selection": False,
        "precision": measurement["precision"],
    }
    for key, required in expected_experiment.items():
        if experiment.get(key) != required:
            raise ValueError(
                f"{report_path}: experiment.{key} expected {required!r}, "
                f"got {experiment.get(key)!r}."
            )
    if resolve_repo_path(experiment.get("data_dir", "")) != resolve_repo_path(
        data["root"]
    ):
        raise ValueError(f"{report_path}: experiment.data_dir mismatch.")
    expected_config = {
        "image_size": measurement["image_size"],
        "diffusion_steps": inference["diffusion_steps"],
        "inner_raar_steps": inference["inner_raar_steps"],
        "raar_beta": inference["raar_beta"],
        "sampling_mode": inference["sampling_mode"],
        "device": measurement["device"],
        "eps": inference["eps"],
    }
    for key, required in expected_config.items():
        if config.get(key) != required:
            raise ValueError(
                f"{report_path}: config.{key} expected {required!r}, "
                f"got {config.get(key)!r}."
            )
    if provenance.get("checkpoint_sha256") != manifest["checkpoint"]["sha256"]:
        raise ValueError(f"{report_path}: checkpoint SHA-256 mismatch.")
    if provenance.get("upstream_repository") != manifest["upstream"]["repository"]:
        raise ValueError(f"{report_path}: upstream repository mismatch.")
    if provenance.get("upstream_commit") != manifest["upstream"]["commit"]:
        raise ValueError(f"{report_path}: upstream commit mismatch.")
    if resolve_repo_path(config.get("checkpoint", "")) != resolve_repo_path(
        manifest["checkpoint"]["path"]
    ):
        raise ValueError(f"{report_path}: unexpected checkpoint path.")

    parsed: list[dict[str, Any]] = []
    for row, sample_index, expected_path in zip(
        rows, observed_indices, expected_paths
    ):
        if str(row.get("failure_type", "")).strip():
            raise ValueError(
                f"{csv_path}: seed={seed}, sample={sample_index} has failure "
                f"{row.get('failure_type')}: {row.get('failure_reason')}."
            )
        report_row = report_rows[sample_index - expected_indices[0]]
        for key in (
            "sample_index",
            "measurement_seed",
            "diffusion_seed",
            "iterations",
            "denoiser_evaluations",
            "inner_raar_steps",
            "forward_calls",
            "adjoint_calls",
            "operator_evaluations",
            "prior_calls",
        ):
            if _int(row, key, csv_path) != _int(report_row, key, report_path):
                raise ValueError(
                    f"Seed {seed}, sample {sample_index}: {key} differs "
                    "between report.json and per_sample.csv."
                )
        for key in ("phase_psnr_db", "runtime_sec", "peak_memory_mb"):
            if _float(row, key, csv_path) != _float(report_row, key, report_path):
                raise ValueError(
                    f"Seed {seed}, sample {sample_index}: {key} differs "
                    "between report.json and per_sample.csv."
                )
        if resolve_repo_path(row.get("image_path", "")) != expected_path.resolve():
            raise ValueError(
                f"{csv_path}: wrong image path for sample {sample_index}."
            )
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
        for key, required in exact.items():
            if _int(row, key, csv_path) != required:
                raise ValueError(
                    f"{csv_path}: seed={seed}, sample={sample_index}, "
                    f"{key} must be {required}."
                )
        if row.get("sampling_mode") != "paper_ddim":
            raise ValueError(f"{csv_path}: sampling mode is not paper_ddim.")
        parsed.append(
            {
                "seed": seed,
                "sample_index": sample_index,
                "image_path": expected_path.relative_to(ROOT_DIR).as_posix(),
                "phase_psnr_db": _float(row, "phase_psnr_db", csv_path),
                "runtime_sec": _float(row, "runtime_sec", csv_path),
                "iterations": _int(row, "iterations", csv_path),
                "forward_calls": _int(row, "forward_calls", csv_path),
                "adjoint_calls": _int(row, "adjoint_calls", csv_path),
                "operator_evaluations": _int(
                    row, "operator_evaluations", csv_path
                ),
                "denoiser_evaluations": _int(
                    row, "denoiser_evaluations", csv_path
                ),
                "peak_memory_mb": _float(row, "peak_memory_mb", csv_path),
            }
        )
    artifact_hashes = {
        path.name: sha256_file(path)
        for path in (csv_path, report_path, progress_path, masks_path)
    }
    return parsed, artifact_hashes


def descriptive(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("Cannot summarize an empty value list.")
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = (
        "phase_psnr_db",
        "runtime_sec",
        "iterations",
        "forward_calls",
        "adjoint_calls",
        "operator_evaluations",
        "denoiser_evaluations",
        "peak_memory_mb",
    )
    return {
        name: descriptive([float(row[name]) for row in rows]) for name in fields
    }


def mean_sd(summary: dict[str, Any], name: str, digits: int) -> str:
    values = summary[name]
    return f"{values['mean']:.{digits}f} ± {values['sample_sd']:.{digits}f}"


def markdown_report(result: dict[str, Any]) -> str:
    lines = [
        "# DiffFPR-CDP confirmatory result",
        "",
        "| Scope | n | PSNR (dB) | Time (s) | Diffusion steps | A calls | A^H calls | Total A/A^H | Denoiser calls | Peak GPU memory (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, summary in result["summaries"].items():
        lines.append(
            f"| {label} | {summary['phase_psnr_db']['n']} | "
            f"{mean_sd(summary, 'phase_psnr_db', 2)} | "
            f"{mean_sd(summary, 'runtime_sec', 3)} | "
            f"{mean_sd(summary, 'iterations', 1)} | "
            f"{mean_sd(summary, 'forward_calls', 1)} | "
            f"{mean_sd(summary, 'adjoint_calls', 1)} | "
            f"{mean_sd(summary, 'operator_evaluations', 1)} | "
            f"{mean_sd(summary, 'denoiser_evaluations', 1)} | "
            f"{mean_sd(summary, 'peak_memory_mb', 1)} |"
        )
    lines.extend(
        [
            "",
            f"Confirmatory holdout: {result['protocol']['num_images']} images × "
            f"{len(result['protocol']['seeds'])} seeds; validation[600:620], "
            "256×256, one uniform-phase mask, 30 dB, 1000-step paper-DDIM, "
            "one inner RAAR step (beta=0.75).",
            "",
            result["disclosure"],
        ]
    )
    return "\n".join(lines) + "\n"


def audit_action(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    current = provenance_lock(manifest_path, manifest)
    print(json.dumps(current, indent=2, sort_keys=True))
    if args.write_lock:
        if not current["checkpoint"]["exists"]:
            raise FileNotFoundError(
                f"Cannot lock: missing {current['checkpoint']['path']}."
            )
        if not current["checkpoint"]["matches"]:
            raise RuntimeError("Cannot lock: official checkpoint SHA-256 mismatch.")
        write_json(args.lock.resolve(), current)
        print(f"[LOCKED] {args.lock.resolve()}")
    elif args.lock.is_file():
        print(
            "[LOCK STATUS] "
            + ("MATCH" if read_json(args.lock) == current else "MISMATCH")
        )


def run_action(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    require_lock(manifest_path, args.lock.resolve(), manifest)
    seeds = requested_seeds(manifest, args.seed)
    jobs = [command_for_seed(manifest, seed, args.python) for seed in seeds]
    for command, save_dir in jobs:
        status = "BLOCKED: non-empty output exists" if nonempty(save_dir) else "ready"
        print(f"[{status}] seed={command[command.index('--seed') + 1]}")
        print(shlex.join(command))
    if not args.execute:
        print("Preview only. Re-run with --execute to launch the frozen jobs.")
        return
    blocked = [save_dir for _, save_dir in jobs if nonempty(save_dir)]
    if blocked:
        raise FileExistsError(
            "Refusing to overwrite non-empty run directories: "
            + ", ".join(path.as_posix() for path in blocked)
        )
    for command, save_dir in jobs:
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"[START] {save_dir.name}", flush=True)
        subprocess.run(command, cwd=ROOT_DIR, check=True)
        seed = int(save_dir.name.removeprefix("seed_"))
        validate_completed_seed(manifest, seed)
        print(f"[PASS] {save_dir.name}", flush=True)


def aggregate_action(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    lock = require_lock(manifest_path, args.lock.resolve(), manifest)
    all_rows: list[dict[str, Any]] = []
    artifacts: dict[str, dict[str, str]] = {}
    summaries: dict[str, Any] = {}
    for seed in manifest["measurement"]["seeds"]:
        rows, hashes = validate_completed_seed(manifest, int(seed))
        all_rows.extend(rows)
        artifacts[f"seed_{seed}"] = hashes
        summaries[f"Seed {seed}"] = summarize_rows(rows)
    expected_total = int(manifest["data"]["num_samples"]) * len(
        manifest["measurement"]["seeds"]
    )
    if len(all_rows) != expected_total:
        raise ValueError(f"Expected {expected_total} total rows, got {len(all_rows)}.")
    summaries["Pooled"] = summarize_rows(all_rows)
    result: dict[str, Any] = {
        "schema_version": 1,
        "method": manifest["method"],
        "protocol": {
            "id": manifest["protocol_id"],
            "split_range": [600, 620],
            "num_images": manifest["data"]["num_samples"],
            "seeds": manifest["measurement"]["seeds"],
            "measurement": manifest["measurement"],
            "inference": manifest["inference"],
            "checkpoint": manifest["checkpoint"],
            "upstream": manifest["upstream"],
            "training_provenance": manifest["training_provenance"],
            "manifest_sha256": lock["manifest_sha256"],
            "evaluation_bank_sha256": lock["evaluation_bank"]["sha256"],
        },
        "disclosure": manifest["disclosure"],
        "summaries": summaries,
        "artifact_sha256": artifacts,
        "rows": all_rows,
    }
    output_dir = args.output_dir.resolve()
    json_path = output_dir / "difffpr_cdp_20x3_values.json"
    md_path = output_dir / "difffpr_cdp_20x3_values.md"
    write_json(json_path, result)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = md_path.with_suffix(md_path.suffix + ".tmp")
    temporary.write_text(markdown_report(result), encoding="utf-8")
    temporary.replace(md_path)
    print(md_path)
    print(markdown_report(result))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    subparsers = parser.add_subparsers(dest="stage", required=True)

    audit = subparsers.add_parser("audit", help="Audit sources/data/checkpoint.")
    audit.add_argument("--write-lock", action="store_true")
    audit.set_defaults(func=audit_action)

    run = subparsers.add_parser("run", help="Preview or execute frozen jobs.")
    run.add_argument(
        "--execute",
        action="store_true",
        help="Actually launch jobs; without this flag only commands are printed.",
    )
    run.add_argument(
        "--seed",
        action="append",
        type=int,
        help="Run one frozen seed (repeatable); default is all three.",
    )
    run.add_argument("--python", default=sys.executable)
    run.set_defaults(func=run_action)

    aggregate = subparsers.add_parser(
        "aggregate", help="Validate 20 rows/seed and generate JSON + Markdown."
    )
    aggregate.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    aggregate.set_defaults(func=aggregate_action)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
