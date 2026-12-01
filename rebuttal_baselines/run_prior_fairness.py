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
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path(__file__).with_name("prior_fairness_manifest.json")
DEFAULT_RUN_ROOT = (
    ROOT / "runs" / "rebuttal_baselines" / "original_baselines" / "prior_fairness"
)
LOCK_PATH = Path(__file__).with_name("original_baselines_prior_fairness_lock.json")
SELECTION_PATH = Path(__file__).with_name(
    "original_baselines_prior_fairness_selection.json"
)
ISOLATED_RUNNER = ROOT / "rebuttal_baselines" / "run_isolated_baseline.py"

METHOD_SPECS = {
    "red_cdp": {
        "script": ROOT / "baselines" / "B7A_on_red.py",
        "checkpoint_key": "red_cdp_drunet",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze, generate, select, and optionally execute the paired prior-off/prior-on "
            "original-project Online-RED CDP rebuttal experiment. DiffFPR is handled "
            "separately until compute instrumentation is integrated."
        )
    )
    parser.add_argument(
        "stage",
        choices=["audit", "validate", "select", "test"],
        help=(
            "audit writes/prints hashes; validate emits the preregistered validation grid; "
            "select chooses validation winners; test emits holdout commands from the frozen selection."
        ),
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument(
        "--methods",
        default="red_cdp",
        help="Currently supported method: red_cdp.",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually execute generated commands. Without this flag the tool is a dry run.",
    )
    parser.add_argument(
        "--write-lock",
        action="store_true",
        help="Write the provenance lock during the audit stage.",
    )
    parser.add_argument(
        "--selection",
        type=Path,
        default=SELECTION_PATH,
        help="Selection file written by select and required by test.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_from_root(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (ROOT / path).resolve()


def selected_methods(raw: str) -> list[str]:
    methods = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = sorted(set(methods) - set(METHOD_SPECS))
    if unknown:
        raise ValueError(
            f"Unsupported methods for this RED-only runner: {', '.join(unknown)}. "
            "TFPnP remains intentionally blocked."
        )
    return methods


def git_head() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def image_bank(manifest: dict[str, Any], bank_name: str) -> list[Path]:
    data = manifest["data"]
    directory = resolve_from_root(data["root"]) / data["split"]
    images = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    )
    bank = data[bank_name]
    start = int(bank["start_index"])
    count = int(bank["count"])
    selected = images[start : start + count]
    if len(selected) != count:
        raise RuntimeError(
            f"{bank_name} expected {count} images from index {start}, found {len(selected)}."
        )
    return selected


def hash_bank(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def checkpoint_state(manifest: dict[str, Any], method: str) -> dict[str, Any]:
    key = METHOD_SPECS[method]["checkpoint_key"]
    entry = manifest["checkpoints"][key]
    path = resolve_from_root(entry["path"])
    return {
        "path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix(),
        "exists": path.is_file(),
        "sha256": sha256_file(path) if path.is_file() else None,
        "source": entry["source"],
    }


def provenance_lock(manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    source_paths = [
        ROOT / "baselines" / "B7A_on_red.py",
        ROOT / "blocks" / "priors" / "drunet_legacy.py",
        ROOT / "blocks" / "solvers" / "on_red.py",
        ISOLATED_RUNNER,
        Path(__file__).resolve(),
        manifest_path.resolve(),
    ]
    return {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head(),
        "manifest_sha256": sha256_file(manifest_path),
        "source_sha256": {
            path.relative_to(ROOT).as_posix(): sha256_file(path) for path in source_paths
        },
        "banks": {
            name: {
                "count": len(paths := image_bank(manifest, name)),
                "start_index": int(manifest["data"][name]["start_index"]),
                "sha256": hash_bank(paths),
                "first": paths[0].relative_to(ROOT).as_posix(),
                "last": paths[-1].relative_to(ROOT).as_posix(),
            }
            for name in ("tuning_bank", "untouched_holdout_bank")
        },
        "checkpoints": {
            method: checkpoint_state(manifest, method) for method in METHOD_SPECS
        },
        "tfpnp_quarantine": manifest["tfpnp_quarantine"],
    }


def require_lock(
    manifest_path: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {LOCK_PATH.relative_to(ROOT)}. Run the audit stage with "
            "--write-lock before validation."
        )
    saved = load_json(LOCK_PATH)
    current = provenance_lock(manifest_path, manifest)
    stable_keys = (
        "schema_version",
        "git_head",
        "manifest_sha256",
        "source_sha256",
        "banks",
        "checkpoints",
        "tfpnp_quarantine",
    )
    mismatches = [key for key in stable_keys if saved.get(key) != current.get(key)]
    if mismatches:
        raise RuntimeError(
            "RED provenance changed after the lock was written: "
            + ", ".join(mismatches)
            + ". Regenerate the audit lock before validation."
        )
    return saved


def common_command(
    manifest: dict[str, Any],
    method: str,
    bank_name: str,
    seed: int,
    save_dir: Path,
    device: str,
) -> list[str]:
    data = manifest["data"]
    bank = data[bank_name]
    measurement = manifest["measurement"]
    return [
        sys.executable,
        str(ISOLATED_RUNNER),
        "--script",
        str(METHOD_SPECS[method]["script"]),
        "--start-index",
        str(bank["start_index"]),
        "--max-samples",
        str(bank["count"]),
        "--chunk-size",
        "25",
        "--save-dir",
        str(save_dir),
        "--python",
        sys.executable,
        "--",
        "--data-dir",
        str(resolve_from_root(data["root"])),
        "--split",
        str(data["split"]),
        "--image-size",
        str(measurement["image_size"]),
        "--num-masks",
        str(measurement["num_masks"]),
        "--mask-design",
        str(measurement["mask_design"]),
        "--snr-db",
        str(measurement["snr_db"]),
        "--seed",
        str(seed),
        "--precision",
        str(measurement["precision"]),
        "--device",
        device,
        "--max-iters",
        str(measurement["max_iterations"]),
        "--no-save-figures",
    ]


def method_args(
    manifest: dict[str, Any],
    method: str,
    prior_strength: float,
    prior_on: bool,
) -> list[str]:
    fixed = manifest["fixed_nonprior_parameters"][method]
    checkpoint = checkpoint_state(manifest, method)
    if prior_on and not checkpoint["exists"]:
        raise FileNotFoundError(
            f"{method} prior-on checkpoint is missing: {checkpoint['path']}. "
            "Materialize and hash the checkpoint before generating prior-on commands."
        )
    checkpoint_value = str(resolve_from_root(checkpoint["path"])) if prior_on else "none"
    base = [
        "--prior-strength",
        str(prior_strength if prior_on else 0.0),
        "--prior-every",
        str(fixed["prior_every"]),
        "--deep-prior-pretrained",
        checkpoint_value,
        "--prior-domain",
        str(fixed["prior_domain"]),
        "--online-batch-frac",
        str(fixed["online_batch_frac"]),
        "--init",
        str(fixed["initializer"]),
    ]
    return [
        *base,
        "--step-size",
        str(fixed["step_size"]),
    ]


def validation_jobs(
    manifest: dict[str, Any],
    methods: list[str],
    run_root: Path,
    device: str,
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    seeds = [int(seed) for seed in manifest["measurement"]["measurement_seeds"]]
    for method in methods:
        grid = manifest["validation_grid"][method]
        for prior_strength, seed in itertools.product(grid["prior_strength"], seeds):
            tag = f"strength_{prior_strength:g}__seed_{seed}"
            save_dir = run_root / "validation" / method / tag
            command = common_command(
                manifest, method, "tuning_bank", seed, save_dir, device
            )
            command.extend(
                method_args(
                    manifest,
                    method,
                    float(prior_strength),
                    prior_on=True,
                )
            )
            jobs.append(
                {
                    "method": method,
                    "prior_on": True,
                    "prior_strength": float(prior_strength),
                    "seed": seed,
                    "save_dir": save_dir,
                    "start_index": int(manifest["data"]["tuning_bank"]["start_index"]),
                    "expected_count": int(manifest["data"]["tuning_bank"]["count"]),
                    "command": command,
                }
            )
    return jobs


def _finite_csv_value(
    row: dict[str, str],
    field: str,
    source: Path,
    sample_index: int,
) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{source}: sample {sample_index} has invalid {field}."
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"{source}: sample {sample_index} has non-finite {field}."
        )
    return value


def read_validation_result(job: dict[str, Any]) -> dict[str, Any]:
    csv_path = job["save_dir"] / "per_sample.csv"
    report_path = job["save_dir"] / "report.json"
    missing = [path for path in (csv_path, report_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing RED validation artifact(s): "
            + ", ".join(str(path) for path in missing)
        )
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected_count = int(job["expected_count"])
    start_index = int(job["start_index"])
    if len(rows) != expected_count:
        raise ValueError(
            f"{csv_path}: expected {expected_count} rows, got {len(rows)}."
        )
    indices: list[int] = []
    psnr_values: list[float] = []
    runtime_values: list[float] = []
    failures = 0
    for row in rows:
        try:
            sample_index = int(row["sample_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{csv_path}: invalid sample_index.") from exc
        indices.append(sample_index)
        failure = str(row.get("failure_type", "") or "").strip()
        if failure:
            failures += 1
            continue
        psnr_values.append(
            _finite_csv_value(row, "phase_psnr_db", csv_path, sample_index)
        )
        runtime_values.append(
            _finite_csv_value(row, "runtime_sec", csv_path, sample_index)
        )
    expected_indices = list(range(start_index, start_index + expected_count))
    if sorted(indices) != expected_indices:
        raise ValueError(
            f"{csv_path}: sample indices are missing, duplicated, or outside "
            f"[{start_index}, {start_index + expected_count})."
        )
    if not psnr_values:
        raise RuntimeError(f"{csv_path}: all {expected_count} validation samples failed.")

    report = load_json(report_path)
    summary = report["summary"]
    if int(summary.get("num_samples", -1)) != expected_count:
        raise ValueError(
            f"{report_path}: summary num_samples does not match {expected_count}."
        )
    report_rows = report.get("rows")
    if not isinstance(report_rows, list) or len(report_rows) != expected_count:
        raise ValueError(
            f"{report_path}: expected {expected_count} report rows."
        )
    report_indices = sorted(int(row["sample_index"]) for row in report_rows)
    if report_indices != expected_indices:
        raise ValueError(
            f"{report_path}: report row indices do not match the tuning bank."
        )
    computed_psnr = mean(psnr_values)
    computed_runtime = mean(runtime_values)
    for field, computed in (
        ("phase_psnr_db_mean", computed_psnr),
        ("runtime_sec_mean", computed_runtime),
    ):
        try:
            reported = float(summary[field])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{report_path}: invalid summary field {field}.") from exc
        if not math.isfinite(reported) or not math.isclose(
            reported, computed, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError(
                f"{report_path}: {field} is inconsistent with per_sample.csv."
            )
    return {
        **job,
        "failures": failures,
        "successful_instances": len(psnr_values),
        "phase_psnr_db_mean": computed_psnr,
        "runtime_sec_mean": computed_runtime,
        "per_sample_sha256": sha256_file(csv_path),
        "report_sha256": sha256_file(report_path),
    }


def select_winners(
    manifest: dict[str, Any],
    methods: list[str],
    run_root: Path,
    lock: dict[str, Any],
) -> dict[str, Any]:
    jobs = validation_jobs(manifest, methods, run_root, device="cuda")
    rows = [read_validation_result(job) for job in jobs]
    winners: dict[str, Any] = {}
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        grouped: dict[float, list[dict[str, Any]]] = {}
        for row in method_rows:
            key = float(row["prior_strength"])
            grouped.setdefault(key, []).append(row)
        expected_seeds = len(manifest["measurement"]["measurement_seeds"])
        candidates = []
        for prior_strength, values in grouped.items():
            if len(values) != expected_seeds:
                raise RuntimeError(
                    f"{method} prior_strength={prior_strength} has "
                    f"{len(values)}/{expected_seeds} seed reports."
                )
            candidates.append(
                {
                    "prior_strength": prior_strength,
                    "failures": sum(value["failures"] for value in values),
                    "successful_instances": sum(
                        value["successful_instances"] for value in values
                    ),
                    "phase_psnr_db_mean": mean(
                        value["phase_psnr_db_mean"] for value in values
                    ),
                    "runtime_sec_mean": mean(
                        value["runtime_sec_mean"] for value in values
                    ),
                    "per_sample_sha256": [
                        value["per_sample_sha256"] for value in values
                    ],
                    "report_sha256": [value["report_sha256"] for value in values],
                }
            )
        candidates.sort(
            key=lambda row: (
                row["failures"],
                -row["phase_psnr_db_mean"],
                row["runtime_sec_mean"],
                row["prior_strength"],
            )
        )
        winners[method] = candidates[0]
    return {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": lock["manifest_sha256"],
        "source_sha256": lock["source_sha256"],
        "tuning_bank_sha256": lock["banks"]["tuning_bank"]["sha256"],
        "checkpoint_sha256": {
            method: lock["checkpoints"][method]["sha256"] for method in methods
        },
        "selection_rule": manifest["selection_rule"],
        "winners": winners,
    }


def require_frozen_selection(
    manifest_path: Path,
    manifest: dict[str, Any],
    selection_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not selection_path.is_file():
        raise FileNotFoundError(
            f"Selection is missing: {selection_path}. Run the select stage before test."
        )
    selection = load_json(selection_path)
    lock = provenance_lock(manifest_path, manifest)
    if selection["manifest_sha256"] != lock["manifest_sha256"]:
        raise RuntimeError("Manifest changed after validation selection.")
    if selection["source_sha256"] != lock["source_sha256"]:
        raise RuntimeError("Audited source changed after validation selection.")
    if selection["tuning_bank_sha256"] != lock["banks"]["tuning_bank"]["sha256"]:
        raise RuntimeError("Tuning bank changed after validation selection.")
    for method, expected in selection["checkpoint_sha256"].items():
        if expected != lock["checkpoints"][method]["sha256"]:
            raise RuntimeError(f"{method} checkpoint changed after selection.")
    return selection, lock


def test_jobs(
    manifest: dict[str, Any],
    methods: list[str],
    run_root: Path,
    device: str,
    selection: dict[str, Any],
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for method in methods:
        winner = selection["winners"][method]
        prior_strength = float(winner["prior_strength"])
        for seed in manifest["measurement"]["measurement_seeds"]:
            for prior_on in (False, True):
                state = "prior_on" if prior_on else "prior_off"
                save_dir = run_root / "holdout" / method / state / f"seed_{seed}"
                command = common_command(
                    manifest,
                    method,
                    "untouched_holdout_bank",
                    int(seed),
                    save_dir,
                    device,
                )
                command.extend(
                    method_args(
                        manifest,
                        method,
                        prior_strength,
                        prior_on=prior_on,
                    )
                )
                jobs.append(
                    {
                        "method": method,
                        "prior_on": prior_on,
                        "prior_strength": prior_strength if prior_on else 0.0,
                        "seed": int(seed),
                        "save_dir": save_dir,
                        "start_index": int(
                            manifest["data"]["untouched_holdout_bank"]["start_index"]
                        ),
                        "expected_count": int(
                            manifest["data"]["untouched_holdout_bank"]["count"]
                        ),
                        "command": command,
                    }
                )
    return jobs


def show_or_execute(jobs: list[dict[str, Any]], execute: bool) -> None:
    print(f"jobs={len(jobs)} execute={execute}")
    for index, job in enumerate(jobs, start=1):
        command_text = shlex.join(str(item) for item in job["command"])
        print(f"[{index:03d}/{len(jobs):03d}] {command_text}", flush=True)
        if execute:
            job["save_dir"].mkdir(parents=True, exist_ok=True)
            subprocess.run(job["command"], cwd=ROOT, check=True)


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    manifest = load_json(manifest_path)
    methods = selected_methods(args.methods)
    run_root = args.run_root.resolve()

    if args.stage == "audit":
        lock = provenance_lock(manifest_path, manifest)
        print(json.dumps(lock, indent=2, sort_keys=True))
        if args.write_lock:
            write_json(LOCK_PATH, lock)
            print(f"wrote {LOCK_PATH.relative_to(ROOT)}")
        return

    if args.stage == "validate":
        lock = require_lock(manifest_path, manifest)
        missing = [
            method for method in methods if not lock["checkpoints"][method]["exists"]
        ]
        if missing:
            raise FileNotFoundError(
                "Missing prior-on checkpoints for: "
                + ", ".join(missing)
                + ". Run audit for expected paths."
            )
        jobs = validation_jobs(manifest, methods, run_root, args.device)
        show_or_execute(jobs, args.execute)
        return

    if args.stage == "select":
        lock = require_lock(manifest_path, manifest)
        selection = select_winners(manifest, methods, run_root, lock)
        write_json(args.selection.resolve(), selection)
        print(json.dumps(selection, indent=2, sort_keys=True))
        print(f"wrote {args.selection.resolve()}")
        return

    selection, lock = require_frozen_selection(
        manifest_path, manifest, args.selection.resolve()
    )
    holdout_hash = lock["banks"]["untouched_holdout_bank"]["sha256"]
    print(f"untouched_holdout_sha256={holdout_hash}")
    jobs = test_jobs(manifest, methods, run_root, args.device, selection)
    show_or_execute(jobs, args.execute)


if __name__ == "__main__":
    main()
