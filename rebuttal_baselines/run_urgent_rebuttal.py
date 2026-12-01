from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rebuttal_baselines.run_prior_fairness import (
    load_json,
    provenance_lock as red_provenance_lock,
    select_winners as select_red_winner,
    test_jobs as red_test_jobs,
    validation_jobs as red_validation_jobs,
)


MANIFEST_PATH = Path(__file__).with_name("urgent_rebuttal_manifest.json")
LOCK_PATH = Path(__file__).with_name("urgent_original_baselines_lock.json")
SELECTION_PATH = Path(__file__).with_name("urgent_original_baselines_selection.json")
RUN_ROOT = ROOT / "runs" / "rebuttal_baselines" / "urgent_original"
ISOLATED_RUNNER = ROOT / "rebuttal_baselines" / "run_isolated_baseline.py"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def current_lock(manifest: dict[str, Any]) -> dict[str, Any]:
    lock = red_provenance_lock(MANIFEST_PATH, manifest)
    lock["urgent_runner_sha256"] = sha256_file(Path(__file__))
    difffpr = ROOT / manifest["checkpoints"]["difffpr"]["path"]
    lock["checkpoints"]["difffpr"] = {
        "path": difffpr.relative_to(ROOT).as_posix(),
        "exists": difffpr.is_file(),
        "sha256": sha256_file(difffpr) if difffpr.is_file() else None,
        "expected_sha256": manifest["checkpoints"]["difffpr"]["sha256"],
    }
    return lock


def require_lock(manifest: dict[str, Any]) -> dict[str, Any]:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {LOCK_PATH.relative_to(ROOT)}; run audit --write-lock."
        )
    saved = load_json(LOCK_PATH)
    current = current_lock(manifest)
    ignored = {"created_utc"}
    keys = set(saved).union(current).difference(ignored)
    mismatches = [key for key in sorted(keys) if saved.get(key) != current.get(key)]
    if mismatches:
        raise RuntimeError(
            "Urgent protocol changed after lock: " + ", ".join(mismatches)
        )
    for name, record in current["checkpoints"].items():
        if not record["exists"]:
            raise FileNotFoundError(f"Missing checkpoint for {name}: {record['path']}")
        expected = record.get("expected_sha256")
        if expected and record["sha256"] != expected:
            raise RuntimeError(f"Checkpoint hash mismatch for {name}.")
    return saved


def append_args(command: list[str], values: dict[str, Any]) -> None:
    for flag, value in values.items():
        if isinstance(value, bool):
            if value:
                command.append(flag)
        else:
            command.extend([flag, str(value)])


def isolated_command(
    *,
    script: str,
    start: int,
    count: int,
    save_dir: Path,
    baseline_args: list[str],
) -> list[str]:
    return [
        sys.executable,
        str(ISOLATED_RUNNER),
        "--script",
        str(ROOT / script),
        "--start-index",
        str(start),
        "--max-samples",
        str(count),
        "--chunk-size",
        "25",
        "--save-dir",
        str(save_dir),
        "--python",
        sys.executable,
        "--",
        *baseline_args,
    ]


def common_control_args(manifest: dict[str, Any], seed: int) -> list[str]:
    data = manifest["data"]
    measurement = manifest["measurement"]
    return [
        "--data-dir",
        str(ROOT / data["root"]),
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
        "--precision",
        str(measurement["precision"]),
        "--device",
        "cuda",
        "--seed",
        str(seed),
        "--eps",
        "1e-8",
        "--log-every",
        "25",
        "--no-save-figures",
    ]


def control_holdout_jobs(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    bank = manifest["data"]["untouched_holdout_bank"]
    jobs: list[dict[str, Any]] = []
    for control in manifest["controls"]:
        for seed in manifest["measurement"]["measurement_seeds"]:
            save_dir = (
                RUN_ROOT / "compute_matched" / control["id"] / f"seed_{seed}"
            )
            baseline_args = common_control_args(manifest, int(seed))
            append_args(baseline_args, control["args"])
            jobs.append(
                {
                    "method": control["id"],
                    "seed": int(seed),
                    "save_dir": save_dir,
                    "start_index": int(bank["start_index"]),
                    "expected_count": int(bank["count"]),
                    "command": isolated_command(
                        script=control["script"],
                        start=int(bank["start_index"]),
                        count=int(bank["count"]),
                        save_dir=save_dir,
                        baseline_args=baseline_args,
                    ),
                }
            )
    return jobs


def complete_artifact(job: dict[str, Any]) -> bool:
    csv_path = job["save_dir"] / "per_sample.csv"
    report_path = job["save_dir"] / "report.json"
    if not csv_path.is_file() or not report_path.is_file():
        return False
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        indices = sorted(int(row["sample_index"]) for row in rows)
        start = int(job["start_index"])
        count = int(job["expected_count"])
        if indices != list(range(start, start + count)):
            return False
        report = load_json(report_path)
        return (
            isinstance(report.get("rows"), list)
            and len(report["rows"]) == count
            and int(report.get("summary", {}).get("num_samples", -1)) == count
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def show_or_execute(jobs: list[dict[str, Any]], execute: bool) -> None:
    pending = [job for job in jobs if not complete_artifact(job)]
    print(
        f"jobs={len(jobs)} complete={len(jobs) - len(pending)} "
        f"pending={len(pending)} execute={execute}"
    )
    for index, job in enumerate(pending, start=1):
        print(
            f"[{index:03d}/{len(pending):03d}] "
            f"{shlex.join(str(item) for item in job['command'])}",
            flush=True,
        )
        if execute:
            subprocess.run(job["command"], cwd=ROOT, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Time-bounded, resumable reviewer-priority rebuttal protocol."
    )
    parser.add_argument(
        "stage",
        choices=["audit", "red-validate", "red-select", "holdout"],
    )
    parser.add_argument("--write-lock", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_json(MANIFEST_PATH)
    if args.stage == "audit":
        lock = current_lock(manifest)
        print(json.dumps(lock, indent=2, sort_keys=True))
        if args.write_lock:
            write_json(LOCK_PATH, lock)
            print(f"wrote {LOCK_PATH.relative_to(ROOT)}")
        return

    lock = require_lock(manifest)
    if args.stage == "red-validate":
        jobs = red_validation_jobs(
            manifest,
            ["red_cdp"],
            RUN_ROOT / "prior_fairness",
            "cuda",
        )
        show_or_execute(jobs, args.execute)
        return

    if args.stage == "red-select":
        selection = select_red_winner(
            manifest,
            ["red_cdp"],
            RUN_ROOT / "prior_fairness",
            lock,
        )
        write_json(SELECTION_PATH, selection)
        print(json.dumps(selection["winners"], indent=2, sort_keys=True))
        print(f"wrote {SELECTION_PATH.relative_to(ROOT)}")
        return

    if not SELECTION_PATH.is_file():
        raise FileNotFoundError("Run red-select before generating holdout commands.")
    selection = load_json(SELECTION_PATH)
    for key in ("manifest_sha256", "source_sha256", "tuning_bank_sha256"):
        expected = {
            "manifest_sha256": lock["manifest_sha256"],
            "source_sha256": lock["source_sha256"],
            "tuning_bank_sha256": lock["banks"]["tuning_bank"]["sha256"],
        }[key]
        if selection.get(key) != expected:
            raise RuntimeError(f"Urgent RED selection provenance mismatch: {key}")
    jobs = control_holdout_jobs(manifest)
    jobs.extend(
        red_test_jobs(
            manifest,
            ["red_cdp"],
            RUN_ROOT / "prior_fairness",
            "cuda",
            selection,
        )
    )
    show_or_execute(jobs, args.execute)


if __name__ == "__main__":
    main()
