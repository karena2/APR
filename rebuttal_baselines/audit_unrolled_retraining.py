from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shlex
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
SEEDS = (101, 202, 303)
TRAIN_SAMPLES = 5000
TRAIN_EPOCHS = 10
SELECTION_START = 500
SELECTION_SAMPLES = 25
HOLDOUT_START = 600
HOLDOUT_SAMPLES = 50
TRAINING_ROOT = Path("runs/rebuttal_baselines/unrolled_training_original")
REPORT_PATH = Path("rebuttal_baselines/unrolled_retraining_acceptance.json")
LOCK_PATH = Path("rebuttal_baselines/unrolled_retraining_acceptance_lock.json")
COMMANDS_SH_PATH = Path("rebuttal_baselines/run_unrolled_holdout_commands.sh")
COMMANDS_MD_PATH = Path("files/Unrolled_Holdout_Commands_NeurIPS_APR.md")


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    directory: str
    script: str
    solver: str
    init_step_size: float
    extra_args: tuple[str, ...] = ()


METHODS = (
    MethodSpec(
        method_id="B8A",
        directory="custom_unrolled_af",
        script="baselines/B8A_unrolled_raf.py",
        solver="unrolled_raf",
        init_step_size=0.25,
    ),
    MethodSpec(
        method_id="B9A",
        directory="fixed_mask_unrolled",
        script="baselines/B9A_unrolled_mask_pr.py",
        solver="unrolled_mask_pr",
        init_step_size=0.25,
        extra_args=("--train-snr-db", "30"),
    ),
    MethodSpec(
        method_id="B10A",
        directory="custom_unfolded_ap",
        script="baselines/B10A_hionet_ap.py",
        solver="hionet_ap",
        init_step_size=1.0,
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def check_equal(
    errors: list[str],
    actual: Any,
    expected: Any,
    label: str,
) -> None:
    if actual != expected:
        errors.append(f"{label}: observed={actual!r}, expected={expected!r}")


def argv_value(argv: list[Any], flag: str) -> str | None:
    values = [str(value) for value in argv]
    try:
        index = values.index(flag)
    except ValueError:
        return None
    return values[index + 1] if index + 1 < len(values) else None


def audit_selection_csv(path: Path, errors: list[str]) -> None:
    if not path.is_file():
        errors.append(f"missing selection CSV: {path}")
        return
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    check_equal(errors, len(rows), SELECTION_SAMPLES, "selection CSV row count")
    try:
        indices = [int(row["sample_index"]) for row in rows]
    except (KeyError, TypeError, ValueError):
        errors.append("selection CSV has invalid or missing sample_index")
        return
    check_equal(
        errors,
        indices,
        list(range(SELECTION_START, SELECTION_START + SELECTION_SAMPLES)),
        "selection CSV indices",
    )


def audit_job(repo_root: Path, spec: MethodSpec, seed: int) -> dict[str, Any]:
    relative_dir = TRAINING_ROOT / spec.directory / f"seed_{seed}"
    job_dir = repo_root / relative_dir
    checkpoint = job_dir / "checkpoint.pt"
    sidecar = job_dir / "checkpoint.pt.manifest.json"
    report_path = job_dir / "report.json"
    errors: list[str] = []
    warnings: list[str] = []

    result: dict[str, Any] = {
        "method": spec.method_id,
        "seed": seed,
        "directory": relative_dir.as_posix(),
        "checkpoint": checkpoint.relative_to(repo_root).as_posix(),
        "manifest": sidecar.relative_to(repo_root).as_posix(),
        "errors": errors,
        "warnings": warnings,
    }

    if not checkpoint.is_file():
        errors.append(f"missing checkpoint: {checkpoint}")
    if not sidecar.is_file():
        errors.append(f"missing manifest: {sidecar}")
        result["accepted"] = False
        return result

    try:
        manifest = read_json(sidecar)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"invalid manifest: {exc}")
        result["accepted"] = False
        return result

    metadata = manifest.get("metadata")
    if not isinstance(metadata, dict):
        errors.append("manifest.metadata is missing or is not an object")
        metadata = {}

    if checkpoint.is_file():
        observed_sha = sha256_file(checkpoint)
        result["checkpoint_sha256"] = observed_sha
        check_equal(
            errors,
            manifest.get("checkpoint_sha256"),
            observed_sha,
            "checkpoint SHA-256",
        )
    elif is_sha256(manifest.get("checkpoint_sha256")):
        result["checkpoint_sha256"] = manifest["checkpoint_sha256"]

    check_equal(errors, metadata.get("format_version"), 2, "metadata format_version")

    config = metadata.get("config")
    if not isinstance(config, dict):
        errors.append("metadata.config is missing or is not an object")
        config = {}
    expected_config = {
        "init": "truncated_spectral",
        "image_size": 256,
        "num_masks": 1,
        "mask_type": "uniform_phase",
        "solver": spec.solver,
        "prior": "small",
        "max_iters": 12,
        "seed": seed,
        "snr_db": 30.0,
        "precision": 32,
    }
    for key, expected in expected_config.items():
        check_equal(errors, config.get(key), expected, f"config.{key}")

    architecture = metadata.get("architecture")
    if not isinstance(architecture, dict):
        errors.append("metadata.architecture is missing or is not an object")
        architecture = {}
    for key, expected in {
        "num_layers": 12,
        "hidden_channels": 32,
        "unrolled_denoiser": "small",
        "init": "truncated_spectral",
    }.items():
        check_equal(errors, architecture.get(key), expected, f"architecture.{key}")

    protocol = metadata.get("protocol")
    if not isinstance(protocol, dict):
        errors.append("metadata.protocol is missing or is not an object")
        protocol = {}
    training = protocol.get("training", {})
    selection = protocol.get("selection", {})
    holdout = protocol.get("untouched_holdout", {})
    if not isinstance(training, dict):
        errors.append("protocol.training is not an object")
        training = {}
    if not isinstance(selection, dict):
        errors.append("protocol.selection is not an object")
        selection = {}
    if not isinstance(holdout, dict):
        errors.append("protocol.untouched_holdout is not an object")
        holdout = {}

    for key, expected in {
        "split": "train",
        "start_index": 0,
        "max_samples": TRAIN_SAMPLES,
        "effective_samples": TRAIN_SAMPLES,
    }.items():
        check_equal(errors, training.get(key), expected, f"protocol.training.{key}")
    for key, expected in {
        "split": "validation",
        "start_index": SELECTION_START,
        "max_samples": SELECTION_SAMPLES,
        "effective_samples": SELECTION_SAMPLES,
        "metric": "phase_psnr_db",
    }.items():
        check_equal(errors, selection.get(key), expected, f"protocol.selection.{key}")
    for key, expected in {
        "split": "validation",
        "start_index": HOLDOUT_START,
        "max_samples": HOLDOUT_SAMPLES,
        "accessed_during_training": False,
    }.items():
        check_equal(errors, holdout.get(key), expected, f"protocol.untouched_holdout.{key}")
    for bank_name, bank in (("training", training), ("selection", selection)):
        if not is_sha256(bank.get("bank_sha256")):
            errors.append(f"protocol.{bank_name}.bank_sha256 is not a SHA-256")
        if not str(bank.get("first_path", "")).strip():
            errors.append(f"protocol.{bank_name}.first_path is missing")
        if not str(bank.get("last_path", "")).strip():
            errors.append(f"protocol.{bank_name}.last_path is missing")

    history = metadata.get("history")
    if not isinstance(history, list):
        errors.append("metadata.history is missing or is not a list")
        history = []
    check_equal(errors, len(history), TRAIN_EPOCHS, "training history length")
    selected_rows = []
    for row in history:
        if not isinstance(row, dict):
            continue
        try:
            is_selected = float(row.get("selected_checkpoint", 0.0)) == 1.0
        except (TypeError, ValueError):
            errors.append("history contains an invalid selected_checkpoint value")
            is_selected = False
        if is_selected:
            selected_rows.append(row)
    check_equal(errors, len(selected_rows), 1, "selected checkpoint row count")
    selected_epochs = selection.get("selected_epochs")
    expected_selected_epochs: list[int] = []
    if len(selected_rows) == 1 and "epoch" in selected_rows[0]:
        try:
            expected_selected_epochs = [int(selected_rows[0]["epoch"])]
        except (TypeError, ValueError):
            errors.append("selected history row has an invalid epoch")
    check_equal(
        errors,
        selected_epochs,
        expected_selected_epochs,
        "protocol.selection.selected_epochs",
    )
    if history:
        try:
            epochs = [
                int(row.get("epoch", -1))
                for row in history
                if isinstance(row, dict)
            ]
        except (TypeError, ValueError):
            epochs = []
            errors.append("training history contains an invalid epoch")
        check_equal(
            errors,
            epochs,
            list(range(1, TRAIN_EPOCHS + 1)),
            "training history epochs",
        )
        if any(
            not isinstance(row, dict) or "selection_phase_psnr_db" not in row
            for row in history
        ):
            errors.append("not every history row records selection_phase_psnr_db")

    reproducibility = metadata.get("reproducibility")
    if not isinstance(reproducibility, dict):
        errors.append("metadata.reproducibility is missing or is not an object")
        reproducibility = {}
    argv = reproducibility.get("argv")
    if not isinstance(argv, list):
        errors.append("reproducibility.argv is missing or is not a list")
        argv = []
    for flag, expected in {
        "--num-masks": "1",
        "--seed": str(seed),
        "--num-layers": "12",
        "--train-epochs": str(TRAIN_EPOCHS),
        "--selection-start-index": str(SELECTION_START),
        "--selection-max-samples": str(SELECTION_SAMPLES),
        "--holdout-start-index": str(HOLDOUT_START),
        "--holdout-max-samples": str(HOLDOUT_SAMPLES),
    }.items():
        check_equal(errors, argv_value(argv, flag), expected, f"argv {flag}")
    if "--eval-only" in [str(value) for value in argv]:
        errors.append("training argv unexpectedly contains --eval-only")
    if not str(reproducibility.get("command", "")).strip():
        errors.append("reproducibility.command is missing")
    environment = reproducibility.get("environment")
    if not isinstance(environment, dict):
        errors.append("reproducibility.environment is missing or is not an object")
        environment = {}
    git_commit = environment.get("git_commit")
    if not isinstance(git_commit, str) or git_commit == "unknown" or len(git_commit) < 7:
        errors.append("environment.git_commit is missing or unknown")
    if environment.get("git_dirty") is True:
        warnings.append(
            "training ran from a dirty worktree; source hashes are required for exact provenance"
        )
    source_hashes = reproducibility.get("source_sha256")
    if not isinstance(source_hashes, dict):
        errors.append("reproducibility.source_sha256 is missing or is not an object")
        source_hashes = {}
    required_sources = {
        spec.script,
        "baselines/unrolled_common.py",
        "config/schema.py",
        "core/operator_cdp.py",
        "utils/baseline_instrumentation.py",
    }
    missing_sources = sorted(required_sources.difference(source_hashes))
    if missing_sources:
        errors.append(f"missing required source hashes: {missing_sources}")
    invalid_source_hashes = [
        name for name, value in source_hashes.items() if not is_sha256(value)
    ]
    if invalid_source_hashes:
        errors.append(f"invalid source hashes: {sorted(invalid_source_hashes)}")

    if not report_path.is_file():
        errors.append(f"missing selection report: {report_path}")
    else:
        try:
            report = read_json(report_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"invalid selection report: {exc}")
            report = {}
        dataset = report.get("dataset", {})
        check_equal(errors, dataset.get("split"), "validation", "report dataset split")
        check_equal(
            errors,
            dataset.get("num_selected_images"),
            SELECTION_SAMPLES,
            "report selection size",
        )
        check_equal(errors, report.get("mask_shape"), [1, 256, 256], "report mask_shape")
        check_equal(
            errors,
            len(report.get("rows", [])),
            SELECTION_SAMPLES,
            "report row count",
        )
        check_equal(errors, report.get("summary", {}).get("num_failures"), 0, "report failures")

    audit_selection_csv(job_dir / "per_sample.csv", errors)
    if not (job_dir / "operator_masks.pt").is_file():
        errors.append(f"missing operator mask artifact: {job_dir / 'operator_masks.pt'}")

    result["accepted"] = not errors
    return result


def audit_all(repo_root: Path) -> dict[str, Any]:
    jobs = [
        audit_job(repo_root, spec, seed)
        for spec in METHODS
        for seed in SEEDS
    ]
    return {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "training": f"train[0:{TRAIN_SAMPLES}]",
            "selection": (
                f"validation[{SELECTION_START}:"
                f"{SELECTION_START + SELECTION_SAMPLES}]"
            ),
            "holdout": (
                f"validation[{HOLDOUT_START}:"
                f"{HOLDOUT_START + HOLDOUT_SAMPLES}]"
            ),
            "num_masks": 1,
            "mask_design": "uniform_phase",
            "snr_db": 30.0,
            "architecture": "12 layers, 32 channels, small proximal",
            "train_epochs": TRAIN_EPOCHS,
        },
        "jobs_expected": len(METHODS) * len(SEEDS),
        "jobs_accepted": sum(bool(job["accepted"]) for job in jobs),
        "accepted": all(bool(job["accepted"]) for job in jobs),
        "jobs": jobs,
    }


def holdout_command(spec: MethodSpec, seed: int) -> list[str]:
    checkpoint = (
        TRAINING_ROOT
        / spec.directory
        / f"seed_{seed}"
        / "checkpoint.pt"
    )
    output_dir = (
        Path("runs/rebuttal_baselines/original_baselines/compute_matched")
        / spec.directory
        / f"seed_{seed}"
    )
    return [
        "python",
        "rebuttal_baselines/run_isolated_baseline.py",
        "--script",
        spec.script,
        "--start-index",
        str(HOLDOUT_START),
        "--max-samples",
        str(HOLDOUT_SAMPLES),
        "--chunk-size",
        "25",
        "--save-dir",
        output_dir.as_posix(),
        "--",
        "--data-dir",
        "data/ffhq256",
        "--split",
        "validation",
        "--image-size",
        "256",
        "--num-masks",
        "1",
        "--mask-design",
        "uniform_phase",
        "--snr-db",
        "30",
        "--precision",
        "32",
        "--device",
        "cuda",
        "--seed",
        str(seed),
        "--num-layers",
        "12",
        "--hidden-channels",
        "32",
        "--unrolled-denoiser",
        "small",
        "--init",
        "truncated_spectral",
        "--init-power-iters",
        "100",
        "--train-epochs",
        str(TRAIN_EPOCHS),
        "--selection-split",
        "validation",
        "--selection-start-index",
        str(SELECTION_START),
        "--selection-max-samples",
        str(SELECTION_SAMPLES),
        "--holdout-split",
        "validation",
        "--holdout-start-index",
        str(HOLDOUT_START),
        "--holdout-max-samples",
        str(HOLDOUT_SAMPLES),
        "--init-step-size",
        str(spec.init_step_size),
        "--checkpoint",
        checkpoint.as_posix(),
        "--eval-only",
        "--eval-batch-size",
        "1",
        "--no-save-figures",
        *spec.extra_args,
    ]


def write_generated_commands(repo_root: Path, audit: dict[str, Any]) -> None:
    lock = {
        "audit_timestamp_utc": audit["audit_timestamp_utc"],
        "accepted": True,
        "checkpoint_sha256": {
            f"{job['method']}/seed_{job['seed']}": job["checkpoint_sha256"]
            for job in audit["jobs"]
        },
    }
    lock_path = repo_root / LOCK_PATH
    lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")

    commands = [
        holdout_command(spec, seed)
        for spec in METHODS
        for seed in SEEDS
    ]
    shell_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "# PyTorch >=2.6 defaults torch.load to weights_only=True. These local",
        "# checkpoints are hash-audited and include trusted training metadata.",
        "export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1",
        "",
        "# Re-audit all checkpoint bytes and manifests before touching the holdout.",
        "python rebuttal_baselines/audit_unrolled_retraining.py --require-pass",
        "",
    ]
    for command in commands:
        shell_lines.append(shlex.join(command))
        shell_lines.append("")
    (repo_root / COMMANDS_SH_PATH).write_text(
        "\n".join(shell_lines),
        encoding="utf-8",
    )

    markdown_lines = [
        "# Comandos finales B8/B9/B10 — holdout",
        "",
        "> GENERADO SÓLO DESPUÉS DE QUE LOS NUEVE MANIFESTS PASARON EL GATE.",
        "",
        (
            f"Cada comando usa `validation[{HOLDOUT_START}:"
            f"{HOLDOUT_START + HOLDOUT_SAMPLES}]`, checkpoint y seed emparejados,"
        ),
        "y aislamiento recursivo de fallos. El script vuelve a auditar todos los",
        "bytes antes de ejecutar el primer trabajo.",
        "",
        "```bash",
        "bash rebuttal_baselines/run_unrolled_holdout_commands.sh",
        "```",
        "",
        "Comandos expandidos:",
        "",
    ]
    for spec in METHODS:
        for seed in SEEDS:
            markdown_lines.extend(
                [
                    f"## {spec.method_id}, seed {seed}",
                    "",
                    "```bash",
                    shlex.join(holdout_command(spec, seed)),
                    "```",
                    "",
                ]
            )
    (repo_root / COMMANDS_MD_PATH).write_text(
        "\n".join(markdown_lines),
        encoding="utf-8",
    )


def verify_acceptance_lock(repo_root: Path, audit: dict[str, Any]) -> list[str]:
    lock_path = repo_root / LOCK_PATH
    if not lock_path.is_file():
        return [f"missing acceptance lock: {lock_path}"]
    try:
        lock = read_json(lock_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [f"invalid acceptance lock: {exc}"]
    expected_hashes = lock.get("checkpoint_sha256")
    observed_hashes = {
        f"{job['method']}/seed_{job['seed']}": job.get("checkpoint_sha256")
        for job in audit["jobs"]
    }
    errors: list[str] = []
    if lock.get("accepted") is not True:
        errors.append("acceptance lock is not marked accepted")
    if expected_hashes != observed_hashes:
        errors.append(
            "checkpoint hashes differ from the frozen acceptance lock; "
            "run a new explicit audit before holdout"
        )
    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the nine one-mask B8/B9/B10 training artifacts. "
            "Generate holdout commands only when every job passes."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=ROOT_DIR,
        help="Repository root; primarily useful for unit tests.",
    )
    parser.add_argument(
        "--require-pass",
        action="store_true",
        help=(
            "Return failure unless all nine jobs pass and match the existing "
            "acceptance lock; do not generate commands."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    repo_root = args.repo_root.resolve()
    audit = audit_all(repo_root)
    report_path = repo_root / REPORT_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print(
        f"Unrolled checkpoint gate: {audit['jobs_accepted']}/"
        f"{audit['jobs_expected']} accepted."
    )
    for job in audit["jobs"]:
        state = "PASS" if job["accepted"] else "FAIL"
        print(f"[{state}] {job['method']} seed={job['seed']}")
        for error in job["errors"]:
            print(f"  ERROR: {error}")
        for warning in job["warnings"]:
            print(f"  WARNING: {warning}")

    lock_errors: list[str] = []
    if args.require_pass and audit["accepted"]:
        lock_errors = verify_acceptance_lock(repo_root, audit)
        audit["acceptance_lock_verified"] = not lock_errors
        audit["acceptance_lock_errors"] = lock_errors
        report_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        for error in lock_errors:
            print(f"LOCK ERROR: {error}")

    if audit["accepted"] and not args.require_pass:
        write_generated_commands(repo_root, audit)
        print(f"Acceptance lock: {repo_root / LOCK_PATH}")
        print(f"Holdout commands: {repo_root / COMMANDS_SH_PATH}")
        print(f"Readable command guide: {repo_root / COMMANDS_MD_PATH}")
    elif not audit["accepted"]:
        print("Holdout commands were not generated.")

    if not audit["accepted"] or lock_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
