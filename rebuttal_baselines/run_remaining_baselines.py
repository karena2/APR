from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path
from statistics import mean
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_MANIFEST = Path(__file__).with_name("remaining_baseline_manifest.json")
LOCK_PATH = Path(__file__).with_name("remaining_baseline_lock.json")
SELECTION_PATH = Path(__file__).with_name("remaining_baseline_selection.json")
RUN_ROOT = ROOT_DIR / "runs" / "rebuttal_baselines" / "original_baselines"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}.")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def image_paths(repo_root: Path, manifest: dict[str, Any]) -> list[Path]:
    data = manifest["data"]
    split_dir = repo_root / data["root"] / data["split"]
    if not split_dir.is_dir():
        raise FileNotFoundError(split_dir)
    paths = sorted(
        path
        for path in split_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No images under {split_dir}")
    return paths


def bank_hash(paths: list[Path], repo_root: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(repo_root).as_posix().encode())
        digest.update(b"\0")
        digest.update(sha256_file(path).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def source_paths(repo_root: Path, manifest: dict[str, Any]) -> list[Path]:
    paths = {
        repo_root / "rebuttal_baselines" / "run_remaining_baselines.py",
        repo_root / "rebuttal_baselines" / "run_isolated_baseline.py",
        repo_root / "baselines" / "_paired_baseline_common.py",
        repo_root / "baselines" / "common.py",
        repo_root / "config" / "schema.py",
        repo_root / "core" / "operator_cdp.py",
        repo_root / "utils" / "baseline_instrumentation.py",
        repo_root / "utils" / "metrics.py",
        repo_root / "blocks" / "init" / "base.py",
        repo_root / "blocks" / "init" / "null.py",
        repo_root / "blocks" / "init" / "truncated_spectral.py",
        repo_root / "blocks" / "likelihoods" / "amplitude.py",
        repo_root / "blocks" / "likelihoods" / "gaussian.py",
        repo_root / "blocks" / "likelihoods" / "robust.py",
        repo_root / "blocks" / "likelihoods" / "phasemax.py",
        repo_root / "blocks" / "solvers" / "ap.py",
        repo_root / "blocks" / "solvers" / "wirtinger_flow.py",
        repo_root / "blocks" / "solvers" / "amplitude_flow.py",
        repo_root / "blocks" / "solvers" / "admm.py",
        repo_root / "blocks" / "solvers" / "phasemax_convex.py",
        repo_root / "blocks" / "solvers" / "raar.py",
        repo_root / "blocks" / "priors" / "difffpr.py",
    }
    for spec in manifest["classical_methods"]:
        paths.add(repo_root / spec["script"])
    for spec in manifest["frozen_controls"]:
        paths.add(repo_root / spec["script"])
    return sorted(paths)


def provenance_lock(repo_root: Path, manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    paths = image_paths(repo_root, manifest)
    data = manifest["data"]
    selection_start = int(data["selection_start_index"])
    selection_count = int(data["selection_num_samples"])
    holdout_start = int(data["holdout_start_index"])
    holdout_count = int(data["holdout_num_samples"])
    selection_paths = paths[selection_start : selection_start + selection_count]
    holdout_paths = paths[holdout_start : holdout_start + holdout_count]
    if len(selection_paths) != selection_count or len(holdout_paths) != holdout_count:
        raise ValueError("Dataset does not contain the frozen selection and holdout ranges.")
    source_hashes = {}
    for path in source_paths(repo_root, manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
        source_hashes[path.relative_to(repo_root).as_posix()] = sha256_file(path)
    checkpoints = {}
    for control in manifest["frozen_controls"]:
        expected = control.get("checkpoint_sha256")
        if not expected:
            continue
        checkpoint_arg = control["args"]["--deep-prior-pretrained"]
        checkpoint = repo_root / checkpoint_arg
        observed = sha256_file(checkpoint) if checkpoint.is_file() else None
        checkpoints[control["id"]] = {
            "path": checkpoint_arg,
            "exists": checkpoint.is_file(),
            "expected_sha256": expected,
            "observed_sha256": observed,
            "matches": observed == expected,
        }
    return {
        "schema_version": 1,
        "manifest_path": manifest_path.relative_to(repo_root).as_posix(),
        "manifest_sha256": sha256_file(manifest_path),
        "source_sha256": source_hashes,
        "banks": {
            "selection": {
                "range": [selection_start, selection_start + selection_count],
                "sha256": bank_hash(selection_paths, repo_root),
            },
            "holdout": {
                "range": [holdout_start, holdout_start + holdout_count],
                "sha256": bank_hash(holdout_paths, repo_root),
            },
        },
        "checkpoints": checkpoints,
    }


def require_lock(repo_root: Path, manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {LOCK_PATH}. Run: python rebuttal_baselines/run_remaining_baselines.py audit --write-lock"
        )
    saved = load_json(LOCK_PATH)
    current = provenance_lock(repo_root, manifest_path, manifest)
    if saved != current:
        raise RuntimeError("Remaining-baseline provenance changed after the lock was written.")
    bad_checkpoints = [
        method
        for method, record in current["checkpoints"].items()
        if not record["matches"]
    ]
    if bad_checkpoints:
        raise RuntimeError(f"Checkpoint hash mismatch for: {bad_checkpoints}")
    return current


def value_slug(value: Any) -> str:
    text = str(value).lower()
    return "".join(character if character.isalnum() else "p" for character in text).strip("p")


def candidate_id(args: dict[str, Any]) -> str:
    return "__".join(
        f"{key.lstrip('-').replace('-', '_')}_{value_slug(value)}"
        for key, value in sorted(args.items())
    )


def candidates(method: dict[str, Any]) -> list[dict[str, Any]]:
    fixed = dict(method.get("fixed_args", {}))
    grid = method.get("grid", {})
    keys = list(grid)
    generated = []
    for values in itertools.product(*(grid[key] for key in keys)):
        variable = dict(zip(keys, values))
        if (
            "--step-size == --phasemax-step" in method.get("constraints", [])
            and variable.get("--step-size") != variable.get("--phasemax-step")
        ):
            continue
        args = {**fixed, **variable}
        generated.append({"candidate_id": candidate_id(args), "args": args})
    return generated


def append_args(command: list[str], values: dict[str, Any]) -> None:
    for flag, value in values.items():
        if isinstance(value, bool):
            if value:
                command.append(flag)
        else:
            command.extend([flag, str(value)])


def common_baseline_args(manifest: dict[str, Any], seed: int) -> list[str]:
    data = manifest["data"]
    measurement = manifest["measurement"]
    return [
        "--data-dir", str(data["root"]),
        "--split", str(data["split"]),
        "--image-size", str(measurement["image_size"]),
        "--num-masks", str(measurement["num_masks"]),
        "--mask-design", str(measurement["mask_design"]),
        "--snr-db", str(measurement["snr_db"]),
        "--precision", str(measurement["precision"]),
        "--device", str(measurement["device"]),
        "--seed", str(seed),
        "--eps", "1e-8",
        "--log-every", "25",
        "--no-save-figures",
    ]


def isolated_command(
    *,
    script: str,
    start: int,
    count: int,
    save_dir: Path,
    runner_args: list[str],
) -> list[str]:
    return [
        "python",
        "rebuttal_baselines/run_isolated_baseline.py",
        "--script", script,
        "--start-index", str(start),
        "--max-samples", str(count),
        "--chunk-size", "25",
        "--save-dir", save_dir.as_posix(),
        "--",
        *runner_args,
    ]


def validation_jobs(
    manifest: dict[str, Any],
    method_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    data = manifest["data"]
    jobs = []
    for method in manifest["classical_methods"]:
        if method_ids is not None and method["id"] not in method_ids:
            continue
        for candidate in candidates(method):
            for seed in manifest["measurement"]["seeds"]:
                save_dir = (
                    RUN_ROOT
                    / "remaining_selection"
                    / method["id"]
                    / candidate["candidate_id"]
                    / f"seed_{seed}"
                )
                args = common_baseline_args(manifest, int(seed))
                append_args(args, candidate["args"])
                jobs.append(
                    {
                        "method": method["id"],
                        "candidate_id": candidate["candidate_id"],
                        "candidate_args": candidate["args"],
                        "seed": int(seed),
                        "save_dir": save_dir,
                        "command": isolated_command(
                            script=method["script"],
                            start=int(data["selection_start_index"]),
                            count=int(data["selection_num_samples"]),
                            save_dir=save_dir,
                            runner_args=args,
                        ),
                    }
                )
    return jobs


def read_candidate_result(
    jobs: list[dict[str, Any]],
    expected_per_seed: int,
    expected_start_index: int,
) -> dict[str, Any]:
    psnr_values: list[float] = []
    runtime_values: list[float] = []
    operator_values: list[float] = []
    failures = 0
    artifact_hashes = {}
    for job in jobs:
        csv_path = job["save_dir"] / "per_sample.csv"
        report_path = job["save_dir"] / "report.json"
        if not csv_path.is_file() or not report_path.is_file():
            raise FileNotFoundError(
                f"Missing validation artifacts for {job['method']} "
                f"{job['candidate_id']} seed={job['seed']}"
            )
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != expected_per_seed:
            raise ValueError(f"{csv_path}: expected {expected_per_seed} rows, got {len(rows)}")
        try:
            observed_indices = [int(row["sample_index"]) for row in rows]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{csv_path}: invalid sample_index.") from exc
        expected_indices = list(
            range(expected_start_index, expected_start_index + expected_per_seed)
        )
        if sorted(observed_indices) != expected_indices:
            raise ValueError(
                f"{csv_path}: sample indices are missing, duplicated, or outside "
                f"[{expected_start_index}, "
                f"{expected_start_index + expected_per_seed})."
            )
        for row in rows:
            failure = str(row.get("failure_type", "") or "").strip()
            try:
                psnr = float(row["phase_psnr_db"])
            except (KeyError, TypeError, ValueError):
                psnr = float("nan")
            if failure or not math.isfinite(psnr):
                failures += 1
                continue
            psnr_values.append(psnr)
            for field, destination in (
                ("runtime_sec", runtime_values),
                ("operator_evaluations", operator_values),
            ):
                try:
                    value = float(row[field])
                except (KeyError, TypeError, ValueError):
                    value = float("nan")
                if math.isfinite(value):
                    destination.append(value)
        report = load_json(report_path)
        report_rows = report.get("rows")
        if not isinstance(report_rows, list) or len(report_rows) != expected_per_seed:
            raise ValueError(
                f"{report_path}: expected {expected_per_seed} report rows."
            )
        try:
            report_indices = sorted(int(row["sample_index"]) for row in report_rows)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{report_path}: invalid sample_index.") from exc
        if report_indices != expected_indices:
            raise ValueError(
                f"{report_path}: report row indices do not match the selection bank."
            )
        summary = report.get("summary")
        if not isinstance(summary, dict) or int(summary.get("num_samples", -1)) != expected_per_seed:
            raise ValueError(
                f"{report_path}: summary num_samples does not match "
                f"{expected_per_seed}."
            )
        artifact_hashes[csv_path.relative_to(ROOT_DIR).as_posix()] = sha256_file(csv_path)
        artifact_hashes[report_path.relative_to(ROOT_DIR).as_posix()] = sha256_file(report_path)
    return {
        "failures": failures,
        "successful_instances": len(psnr_values),
        "phase_psnr_db_mean": mean(psnr_values) if psnr_values else None,
        "operator_evaluations_mean": mean(operator_values) if operator_values else None,
        "runtime_sec_mean": mean(runtime_values) if runtime_values else None,
        "artifact_sha256": artifact_hashes,
    }


def select_best_candidate(
    method_id: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    eligible = [
        record for record in records if record["successful_instances"] > 0
    ]
    if not eligible:
        raise RuntimeError(
            f"{method_id}: all validation candidates failed on every "
            "seed-image instance; selection is blocked."
        )
    eligible.sort(
        key=lambda record: (
            record["failures"],
            -record["phase_psnr_db_mean"],
            (
                record["operator_evaluations_mean"]
                if record["operator_evaluations_mean"] is not None
                else math.inf
            ),
            (
                record["runtime_sec_mean"]
                if record["runtime_sec_mean"] is not None
                else math.inf
            ),
            record["candidate_id"],
        )
    )
    return eligible[0]


def select_winners(manifest: dict[str, Any], lock: dict[str, Any]) -> dict[str, Any]:
    all_jobs = validation_jobs(manifest)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for job in all_jobs:
        grouped.setdefault((job["method"], job["candidate_id"]), []).append(job)
    winners = {}
    candidates_report = {}
    expected = int(manifest["data"]["selection_num_samples"])
    expected_start = int(manifest["data"]["selection_start_index"])
    for method in manifest["classical_methods"]:
        records = []
        for candidate in candidates(method):
            jobs = grouped[(method["id"], candidate["candidate_id"])]
            result = read_candidate_result(jobs, expected, expected_start)
            record = {**candidate, **result}
            records.append(record)
        winners[method["id"]] = select_best_candidate(method["id"], records)
        candidates_report[method["id"]] = records
    return {
        "schema_version": 1,
        "manifest_sha256": lock["manifest_sha256"],
        "source_sha256": lock["source_sha256"],
        "selection_bank_sha256": lock["banks"]["selection"]["sha256"],
        "holdout_bank_sha256_at_selection": lock["banks"]["holdout"]["sha256"],
        "selection_rule": manifest["selection_rule"],
        "winners": winners,
        "candidates": candidates_report,
    }


def require_selection(manifest: dict[str, Any], lock: dict[str, Any]) -> dict[str, Any]:
    if not SELECTION_PATH.is_file():
        raise FileNotFoundError(f"Missing {SELECTION_PATH}; run the select stage.")
    selection = load_json(SELECTION_PATH)
    checks = {
        "manifest_sha256": lock["manifest_sha256"],
        "source_sha256": lock["source_sha256"],
        "selection_bank_sha256": lock["banks"]["selection"]["sha256"],
        "holdout_bank_sha256_at_selection": lock["banks"]["holdout"]["sha256"],
    }
    for key, expected in checks.items():
        if selection.get(key) != expected:
            raise RuntimeError(f"Selection provenance mismatch: {key}")
    for method in manifest["classical_methods"]:
        winner = selection["winners"].get(method["id"])
        if not isinstance(winner, dict):
            raise RuntimeError(f"Selection has no winner for {method['id']}")
        for relative, expected_hash in winner["artifact_sha256"].items():
            path = ROOT_DIR / relative
            if not path.is_file() or sha256_file(path) != expected_hash:
                raise RuntimeError(f"Selected validation artifact changed: {path}")
    return selection


def holdout_jobs(manifest: dict[str, Any], selection: dict[str, Any]) -> list[dict[str, Any]]:
    data = manifest["data"]
    jobs = []
    for method in manifest["classical_methods"]:
        winner = selection["winners"][method["id"]]
        for seed in manifest["measurement"]["seeds"]:
            save_dir = RUN_ROOT / "compute_matched" / method["id"] / f"seed_{seed}"
            args = common_baseline_args(manifest, int(seed))
            append_args(args, winner["args"])
            jobs.append(
                {
                    "method": method["id"],
                    "seed": int(seed),
                    "save_dir": save_dir,
                    "command": isolated_command(
                        script=method["script"],
                        start=int(data["holdout_start_index"]),
                        count=int(data["holdout_num_samples"]),
                        save_dir=save_dir,
                        runner_args=args,
                    ),
                }
            )
    for control in manifest["frozen_controls"]:
        for seed in manifest["measurement"]["seeds"]:
            save_dir = RUN_ROOT / "compute_matched" / control["id"] / f"seed_{seed}"
            args = common_baseline_args(manifest, int(seed))
            append_args(args, control["args"])
            jobs.append(
                {
                    "method": control["id"],
                    "seed": int(seed),
                    "save_dir": save_dir,
                    "command": isolated_command(
                        script=control["script"],
                        start=int(data["holdout_start_index"]),
                        count=int(data["holdout_num_samples"]),
                        save_dir=save_dir,
                        runner_args=args,
                    ),
                }
            )
    return jobs


def show_or_execute(jobs: list[dict[str, Any]], execute: bool) -> None:
    print(f"jobs={len(jobs)} execute={execute}")
    for index, job in enumerate(jobs, start=1):
        print(
            f"[{index:03d}/{len(jobs):03d}] "
            f"{shlex.join(str(item) for item in job['command'])}",
            flush=True,
        )
        if execute:
            subprocess.run(job["command"], cwd=ROOT_DIR, check=True)


def require_global_holdout_gates() -> None:
    from rebuttal_baselines.audit_unrolled_retraining import (
        audit_all as audit_unrolled,
        verify_acceptance_lock,
    )
    from rebuttal_baselines.run_prior_fairness import (
        DEFAULT_MANIFEST as RED_MANIFEST_PATH,
        SELECTION_PATH as RED_SELECTION_PATH,
        require_frozen_selection,
    )

    unrolled_audit = audit_unrolled(ROOT_DIR)
    if not unrolled_audit["accepted"]:
        raise RuntimeError(
            "Global holdout blocked: unrolled checkpoint gate is not 9/9."
        )
    unrolled_lock_errors = verify_acceptance_lock(ROOT_DIR, unrolled_audit)
    if unrolled_lock_errors:
        raise RuntimeError(
            "Global holdout blocked by unrolled acceptance lock: "
            + "; ".join(unrolled_lock_errors)
        )
    red_manifest = load_json(RED_MANIFEST_PATH)
    try:
        require_frozen_selection(
            RED_MANIFEST_PATH,
            red_manifest,
            RED_SELECTION_PATH,
        )
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"Global holdout blocked by RED selection gate: {exc}"
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze, select, and generate remaining baseline commands."
    )
    parser.add_argument("stage", choices=["audit", "validate", "select", "test"])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--write-lock", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--methods",
        nargs="+",
        help=(
            "Validation-only method filter. This permits a method-scoped rerun "
            "after a documented validation amendment without touching other "
            "baseline artifacts."
        ),
    )
    parser.add_argument(
        "--allow-partial-gates",
        action="store_true",
        help="Preview holdout commands before unrolled/RED gates pass; execution remains forbidden.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    manifest_path = args.manifest.resolve()
    manifest = load_json(manifest_path)
    requested_methods = set(args.methods) if args.methods else None
    known_methods = {
        method["id"] for method in manifest["classical_methods"]
    }
    if requested_methods:
        unknown = sorted(requested_methods.difference(known_methods))
        if unknown:
            raise ValueError(f"Unknown classical methods: {unknown}")
        if args.stage != "validate":
            raise ValueError("--methods is supported only for the validate stage.")
    if args.stage == "audit":
        lock = provenance_lock(ROOT_DIR, manifest_path, manifest)
        print(json.dumps(lock, indent=2))
        if args.write_lock:
            write_json(LOCK_PATH, lock)
            print(f"Wrote {LOCK_PATH}")
        return
    lock = require_lock(ROOT_DIR, manifest_path, manifest)
    if args.stage == "validate":
        show_or_execute(validation_jobs(manifest, requested_methods), args.execute)
        return
    if args.stage == "select":
        selection = select_winners(manifest, lock)
        write_json(SELECTION_PATH, selection)
        print(json.dumps(selection["winners"], indent=2))
        print(f"Wrote {SELECTION_PATH}")
        return
    selection = require_selection(manifest, lock)
    if args.allow_partial_gates:
        if args.execute:
            raise RuntimeError("--allow-partial-gates permits preview only, never execution.")
        print("WARNING: previewing while global unrolled/RED holdout gates remain unchecked.")
    else:
        require_global_holdout_gates()
    show_or_execute(holdout_jobs(manifest, selection), args.execute)


if __name__ == "__main__":
    main()
