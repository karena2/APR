from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rebuttal_baselines import run_remaining_baselines as base


DEFAULT_MANIFEST = Path(__file__).with_name(
    "tuned_diffusion_raar_5x20_manifest.json"
)
LOCK_PATH = Path(__file__).with_name("tuned_diffusion_raar_5x20_lock.json")
SELECTION_PATH = Path(__file__).with_name(
    "tuned_diffusion_raar_5x20_selection.json"
)
RUN_ROOT = (
    ROOT_DIR / "runs" / "rebuttal_baselines" / "tuned_diffusion_raar_5x20"
)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tune the local diffusion-regularized RAAR adaptation on five "
            "training images and evaluate a paired off/on comparison on "
            "twenty held-out validation images."
        )
    )
    parser.add_argument("stage", choices=["audit", "validate", "select", "test"])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--write-lock", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser


def split_images(root: Path, split: str) -> list[Path]:
    split_dir = root / split
    paths = sorted(
        path
        for path in split_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No images under {split_dir}")
    return paths


def selected_bank(
    manifest: dict[str, Any],
    *,
    kind: str,
) -> list[Path]:
    data = manifest["data"]
    root = ROOT_DIR / data["root"]
    split = str(data[f"{kind}_split"])
    start = int(data[f"{kind}_start_index"])
    count = int(data[f"{kind}_num_samples"])
    paths = split_images(root, split)[start : start + count]
    if len(paths) != count:
        raise ValueError(f"{kind} bank has {len(paths)} images; expected {count}.")
    return paths


def bank_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(ROOT_DIR).as_posix().encode())
        digest.update(b"\0")
        digest.update(base.sha256_file(path).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def provenance_lock(
    manifest_path: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    checkpoint = ROOT_DIR / manifest["checkpoint"]["path"]
    sources = [
        Path(__file__).resolve(),
        ROOT_DIR / "baselines" / "B6_difffpr.py",
        ROOT_DIR / "blocks" / "solvers" / "raar.py",
        ROOT_DIR / "blocks" / "priors" / "difffpr.py",
        ROOT_DIR / "core" / "operator_cdp.py",
        ROOT_DIR / "utils" / "baseline_instrumentation.py",
    ]
    observed_checkpoint = (
        base.sha256_file(checkpoint) if checkpoint.is_file() else None
    )
    return {
        "schema_version": 1,
        "manifest_sha256": base.sha256_file(manifest_path),
        "source_sha256": {
            path.relative_to(ROOT_DIR).as_posix(): base.sha256_file(path)
            for path in sources
        },
        "checkpoint": {
            "path": checkpoint.relative_to(ROOT_DIR).as_posix(),
            "expected_sha256": manifest["checkpoint"]["sha256"],
            "observed_sha256": observed_checkpoint,
            "matches": observed_checkpoint == manifest["checkpoint"]["sha256"],
        },
        "banks": {
            "selection": {
                "split": manifest["data"]["selection_split"],
                "range": [
                    int(manifest["data"]["selection_start_index"]),
                    int(manifest["data"]["selection_start_index"])
                    + int(manifest["data"]["selection_num_samples"]),
                ],
                "sha256": bank_hash(selected_bank(manifest, kind="selection")),
            },
            "holdout": {
                "split": manifest["data"]["holdout_split"],
                "range": [
                    int(manifest["data"]["holdout_start_index"]),
                    int(manifest["data"]["holdout_start_index"])
                    + int(manifest["data"]["holdout_num_samples"]),
                ],
                "sha256": bank_hash(selected_bank(manifest, kind="holdout")),
            },
        },
    }


def require_lock(
    manifest_path: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    if not LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing {LOCK_PATH}; run audit --write-lock.")
    saved = base.load_json(LOCK_PATH)
    current = provenance_lock(manifest_path, manifest)
    if saved != current:
        raise RuntimeError("Tuning provenance changed after the lock was written.")
    if not current["checkpoint"]["matches"]:
        raise RuntimeError("Diffusion checkpoint hash mismatch.")
    return current


def candidates(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    grid = manifest["grid"]
    keys = list(grid)
    output = []
    for values in itertools.product(*(grid[key] for key in keys)):
        args = {**manifest["fixed_args"], **dict(zip(keys, values))}
        output.append(
            {
                "candidate_id": base.candidate_id(args),
                "args": args,
            }
        )
    return output


def common_args(
    manifest: dict[str, Any],
    *,
    split: str,
    seed: int,
) -> list[str]:
    measurement = manifest["measurement"]
    return [
        "--data-dir", str(manifest["data"]["root"]),
        "--split", split,
        "--image-size", str(measurement["image_size"]),
        "--num-masks", str(measurement["num_masks"]),
        "--mask-design", str(measurement["mask_design"]),
        "--snr-db", str(measurement["snr_db"]),
        "--precision", str(measurement["precision"]),
        "--device", str(measurement["device"]),
        "--seed", str(seed),
        "--eps", "1e-8",
        "--log-every", "5",
        "--no-save-figures",
    ]


def validation_jobs(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    data = manifest["data"]
    jobs = []
    for candidate in candidates(manifest):
        for seed in manifest["measurement"]["seeds"]:
            save_dir = (
                RUN_ROOT
                / "selection"
                / candidate["candidate_id"]
                / f"seed_{seed}"
            )
            args = common_args(
                manifest,
                split=str(data["selection_split"]),
                seed=int(seed),
            )
            base.append_args(args, candidate["args"])
            jobs.append(
                {
                    "method": "local_diffusion_raar",
                    "candidate_id": candidate["candidate_id"],
                    "candidate_args": candidate["args"],
                    "seed": int(seed),
                    "save_dir": save_dir,
                    "command": base.isolated_command(
                        script="baselines/B6_difffpr.py",
                        start=int(data["selection_start_index"]),
                        count=int(data["selection_num_samples"]),
                        save_dir=save_dir,
                        runner_args=args,
                    ),
                }
            )
    return jobs


def select_winner(
    manifest: dict[str, Any],
    lock: dict[str, Any],
) -> dict[str, Any]:
    jobs = validation_jobs(manifest)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for job in jobs:
        grouped.setdefault(job["candidate_id"], []).append(job)
    records = []
    for candidate in candidates(manifest):
        result = base.read_candidate_result(
            grouped[candidate["candidate_id"]],
            int(manifest["data"]["selection_num_samples"]),
            int(manifest["data"]["selection_start_index"]),
        )
        records.append({**candidate, **result})
    winner = base.select_best_candidate("local_diffusion_raar", records)
    return {
        "schema_version": 1,
        "manifest_sha256": lock["manifest_sha256"],
        "source_sha256": lock["source_sha256"],
        "selection_bank_sha256": lock["banks"]["selection"]["sha256"],
        "holdout_bank_sha256_at_selection": lock["banks"]["holdout"]["sha256"],
        "selection_rule": manifest["selection_rule"],
        "winner": winner,
        "candidates": records,
    }


def require_selection(
    manifest_path: Path,
    manifest: dict[str, Any],
    lock: dict[str, Any],
) -> dict[str, Any]:
    if not SELECTION_PATH.is_file():
        raise FileNotFoundError(f"Missing {SELECTION_PATH}; run select.")
    selection = base.load_json(SELECTION_PATH)
    expected = {
        "manifest_sha256": lock["manifest_sha256"],
        "source_sha256": lock["source_sha256"],
        "selection_bank_sha256": lock["banks"]["selection"]["sha256"],
        "holdout_bank_sha256_at_selection": lock["banks"]["holdout"]["sha256"],
    }
    for key, value in expected.items():
        if selection.get(key) != value:
            raise RuntimeError(f"Selection provenance mismatch: {key}")
    for relative, digest in selection["winner"]["artifact_sha256"].items():
        path = ROOT_DIR / relative
        if not path.is_file() or base.sha256_file(path) != digest:
            raise RuntimeError(f"Selected tuning artifact changed: {path}")
    return selection


def holdout_jobs(
    manifest: dict[str, Any],
    selection: dict[str, Any],
) -> list[dict[str, Any]]:
    data = manifest["data"]
    on_args = dict(selection["winner"]["args"])
    off_args = dict(on_args)
    off_args["--prior-strength"] = 0.0
    off_args["--deep-prior-pretrained"] = "none"
    off_args.pop("--no-auto-download-pretrained", None)
    jobs = []
    for method_id, method_args in (
        ("raar_control", off_args),
        ("diffusion_raar_on", on_args),
    ):
        for seed in manifest["measurement"]["seeds"]:
            save_dir = RUN_ROOT / "holdout" / method_id / f"seed_{seed}"
            args = common_args(
                manifest,
                split=str(data["holdout_split"]),
                seed=int(seed),
            )
            base.append_args(args, method_args)
            jobs.append(
                {
                    "method": method_id,
                    "seed": int(seed),
                    "save_dir": save_dir,
                    "command": base.isolated_command(
                        script="baselines/B6_difffpr.py",
                        start=int(data["holdout_start_index"]),
                        count=int(data["holdout_num_samples"]),
                        save_dir=save_dir,
                        runner_args=args,
                    ),
                }
            )
    return jobs


def main() -> None:
    args = build_parser().parse_args()
    manifest_path = args.manifest.resolve()
    manifest = base.load_json(manifest_path)
    if args.stage == "audit":
        lock = provenance_lock(manifest_path, manifest)
        print(json.dumps(lock, indent=2))
        if args.write_lock:
            base.write_json(LOCK_PATH, lock)
            print(f"Wrote {LOCK_PATH}")
        return
    lock = require_lock(manifest_path, manifest)
    if args.stage == "validate":
        base.show_or_execute(validation_jobs(manifest), args.execute)
        return
    if args.stage == "select":
        selection = select_winner(manifest, lock)
        base.write_json(SELECTION_PATH, selection)
        print(json.dumps(selection["winner"], indent=2))
        print(f"Wrote {SELECTION_PATH}")
        return
    selection = require_selection(manifest_path, manifest, lock)
    base.show_or_execute(holdout_jobs(manifest, selection), args.execute)


if __name__ == "__main__":
    main()
