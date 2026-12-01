#!/usr/bin/env python3
"""Resumable OOD evaluation matrix for the frozen B12 agent."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NUM_MASKS = 1
MAX_ITERS = 600
MASK_DESIGN = "uniform_phase"
SNR_DB = 30.0
MEASUREMENT_SEED = 0
SOURCE_FILES = (
    "ood/run_ood.py",
    "ood/seeded_b12_eval.py",
    "ood/prepare_imagenet_subset.py",
    "ood/prepare_imagenet_parquet_subset.py",
    "ood/summarize_ood.py",
    "baselines/B12_agentic_selector.py",
    "baselines/common.py",
    "baselines/unrolled_common.py",
    "utils/metrics.py",
)
SOURCE_DIRS = (
    "Agent",
    "blocks/init",
    "blocks/likelihoods",
    "blocks/priors",
    "blocks/solvers",
    "config",
    "core",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run frozen-policy FFHQ/ImageNet content and dimension OOD evaluation."
    )
    parser.add_argument("--ffhq-dir", type=Path, required=True)
    parser.add_argument("--imagenet-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Defaults to runs/ood/b12/<protocol>.",
    )
    parser.add_argument(
        "--protocol",
        choices=["minimal", "full"],
        default="minimal",
        help=(
            "minimal: FFHQ at 128/256/512 and ImageNet at 256; "
            "full: both datasets at 128/256/512."
        ),
    )
    parser.add_argument("--num-images", type=int, default=100)
    parser.add_argument("--chunk-size", type=int, default=10)
    parser.add_argument(
        "--action-seed-base",
        type=int,
        default=202604,
        help="Each chunk uses action_seed_base + its start index.",
    )
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--snr-db", type=float, default=SNR_DB, help="Measurement SNR (paper: 30).")
    parser.add_argument("--num-masks", type=int, default=NUM_MASKS, help="Snapshots L (paper OOD: 1).")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["ffhq", "imagenet"],
        default=None,
        help="Restrict to these datasets (default: both).",
    )
    parser.add_argument(
        "--resolutions",
        type=int,
        nargs="+",
        default=None,
        help="Override the grid sizes of every selected dataset, e.g. --resolutions 128 256 512.",
    )
    parser.add_argument(
        "--init",
        choices=["truncated_spectral", "bregman_spectral"],
        default="truncated_spectral",
        help=(
            "APR initializer. bregman_spectral uses the runner defaults (KL, upper tail, keep 0.25), "
            "as in the reported B12B runs; output defaults to runs/ood/b12b/<protocol>."
        ),
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/baselines/B12_agentic_selector/controller.pt"))
    parser.add_argument("--learned-checkpoint", type=Path, default=Path("runs/baselines/B8A_unrolled_raf/checkpoint.pt"))
    parser.add_argument("--drunet", type=Path, default=Path("weights/rebuttal/drunet_deepinv_gray_finetune_26k.pth"))
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="Rerun already complete chunks.")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Permit CPU execution. By default the runner fails if CUDA is unavailable.",
    )
    return parser


def absolute(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def validation_images(data_dir: Path) -> list[Path]:
    candidates = [data_dir / "validation", data_dir / "val", data_dir / "test"]
    split_dirs = [path for path in candidates if path.is_dir()]
    if not split_dirs:
        raise FileNotFoundError(
            f"No validation/, val/, or test/ split found under {data_dir}."
        )
    return sorted(
        path
        for split_dir in split_dirs
        for path in split_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes() -> dict[str, str]:
    relative_paths = {Path(relative) for relative in SOURCE_FILES}
    for relative_dir in SOURCE_DIRS:
        relative_paths.update(
            path.relative_to(PROJECT_ROOT)
            for path in (PROJECT_ROOT / relative_dir).rglob("*.py")
        )
    return {
        path.as_posix(): sha256_file(PROJECT_ROOT / path)
        for path in sorted(relative_paths)
    }


def hash_image_bank(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def chunk_complete(
    report_path: Path,
    start: int,
    count: int,
    resolution: int,
    data_dir: Path,
    expected_paths: list[Path],
    provenance_path: Path,
    expected_provenance: dict[str, object],
) -> bool:
    if not report_path.is_file() or not provenance_path.is_file():
        return False
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        rows = payload["rows"]
        indices = [int(row["sample_index"]) for row in rows]
        reported_paths = [str(row["image_path"]) for row in rows]
        config = payload["config"]
        return (
            len(rows) == count
            and indices == list(range(start, start + count))
            and reported_paths == [path.as_posix() for path in expected_paths]
            and Path(payload["dataset"]["path"]).resolve() == data_dir
            and int(config["image_size"]) == resolution
            and int(config["num_masks"]) == NUM_MASKS
            and str(config["mask_type"]) == MASK_DESIGN
            and int(config["max_iters"]) == MAX_ITERS
            and int(config["seed"]) == MEASUREMENT_SEED
            and float(config["snr_db"]) == SNR_DB
            and bool(payload["agent"]["stochastic_eval_actions"])
            and provenance == expected_provenance
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def validate_imagenet_subset(data_dir: Path, num_images: int) -> None:
    manifest_path = data_dir / "subset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"ImageNet subset manifest not found: {manifest_path}. "
            "Prepare it with ood/prepare_imagenet_subset.py so class diversity is auditable."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dataset = str(manifest["dataset"])
        manifest_count = int(manifest["num_images"])
        distinct_classes = int(manifest["num_distinct_classes"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid ImageNet subset manifest: {manifest_path}") from error
    if "ImageNet-1K validation" not in dataset:
        raise ValueError(f"Unexpected dataset identity in {manifest_path}: {dataset!r}")
    if manifest_count < num_images or distinct_classes < num_images:
        raise ValueError(
            f"The ImageNet manifest has {manifest_count} images from {distinct_classes} classes; "
            f"the protocol requires at least {num_images} distinct classes."
        )


def write_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    args = build_parser().parse_args()
    if args.num_images <= 0 or args.chunk_size <= 0:
        raise ValueError("--num-images and --chunk-size must be positive.")
    data_dirs = {
        "ffhq": absolute(args.ffhq_dir),
        "imagenet": absolute(args.imagenet_dir),
    }
    global SNR_DB, NUM_MASKS
    SNR_DB, NUM_MASKS = float(args.snr_db), int(args.num_masks)
    condition_resolutions = {
        "ffhq": [128, 256, 512],
        "imagenet": [256] if args.protocol == "minimal" else [128, 256, 512],
    }
    if args.datasets:
        condition_resolutions = {k: v for k, v in condition_resolutions.items() if k in args.datasets}
    if args.resolutions:
        condition_resolutions = {k: list(args.resolutions) for k in condition_resolutions}
    variant = args.protocol
    if SNR_DB != 30.0:
        variant += f"_snr{SNR_DB:g}"
    if NUM_MASKS != 1:
        variant += f"_L{NUM_MASKS}"
    if args.datasets:
        variant += "_" + "-".join(sorted(condition_resolutions))
    if args.resolutions:
        variant += "_r" + "-".join(str(r) for r in args.resolutions)
    output = absolute(
        args.output
        if args.output is not None
        else Path("runs") / "ood" / ("b12b" if args.init == "bregman_spectral" else "b12") / variant
    )
    checkpoint = absolute(args.checkpoint)
    learned_checkpoint = absolute(args.learned_checkpoint)
    drunet = absolute(args.drunet)
    python = args.python.expanduser().resolve()
    required = [checkpoint, learned_checkpoint, drunet, python]
    missing = [path.as_posix() for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required files: {missing}")
    artifact_hashes = {
        "controller_checkpoint_sha256": sha256_file(checkpoint),
        "learned_checkpoint_sha256": sha256_file(learned_checkpoint),
        "drunet_sha256": sha256_file(drunet),
    }
    code_hashes = source_hashes()

    validate_imagenet_subset(data_dirs["imagenet"], args.num_images)
    selected_images: dict[str, list[Path]] = {}
    for dataset in condition_resolutions:
        images = validation_images(data_dirs[dataset])
        if len(images) < args.num_images:
            raise ValueError(
                f"{dataset} contains {len(images)} validation images; "
                f"{args.num_images} are required."
            )
        selected_images[dataset] = images[: args.num_images]
    dataset_bank_hashes = {
        dataset: hash_image_bank(paths)
        for dataset, paths in selected_images.items()
    }

    manifest_path = output / "run_manifest.json"
    manifest = {
        "protocol": (
            "frozen B12 policy; ImageNet content OOD and grid-resolution transfer"
        ),
        "protocol_variant": args.protocol,
        "init": args.init,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": PROJECT_ROOT.as_posix(),
        "datasets": {name: path.as_posix() for name, path in data_dirs.items()},
        "conditions_requested": condition_resolutions,
        "num_images": args.num_images,
        "chunk_size": args.chunk_size,
        "measurement_seed": MEASUREMENT_SEED,
        "action_seed_base": int(args.action_seed_base),
        "stochastic_eval_actions": True,
        "snr_db": SNR_DB,
        "num_masks": NUM_MASKS,
        "mask_design": MASK_DESIGN,
        "max_iters": MAX_ITERS,
        "checkpoint": checkpoint.as_posix(),
        "learned_checkpoint": learned_checkpoint.as_posix(),
        "drunet": drunet.as_posix(),
        "artifact_hashes": artifact_hashes,
        "source_sha256": code_hashes,
        "dataset_bank_sha256": dataset_bank_hashes,
        "conditions": {},
    }
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["created_utc"] = old.get("created_utc", manifest["created_utc"])
        manifest["conditions"] = old.get("conditions", {})
    write_manifest(manifest_path, manifest)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    if not args.dry_run and not args.allow_cpu:
        probe = subprocess.run(
            [
                python.as_posix(),
                "-c",
                (
                    "import torch; "
                    "assert torch.cuda.is_available(), 'CUDA is unavailable'; "
                    "print(torch.cuda.get_device_name(0))"
                ),
            ],
            cwd=PROJECT_ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        if probe.returncode != 0:
            detail = (probe.stderr or probe.stdout).strip()
            raise RuntimeError(
                "CUDA preflight failed. The baseline otherwise falls back silently to CPU. "
                f"Details: {detail}"
            )
        print(f"CUDA preflight: {probe.stdout.strip()}")
    seeded_launcher = PROJECT_ROOT / "ood" / "seeded_b12_eval.py"
    for dataset, resolutions in condition_resolutions.items():
        for resolution in resolutions:
            condition = f"{dataset}/r{resolution}"
            condition_record = manifest["conditions"].setdefault(condition, {"chunks": {}})
            for start in range(0, args.num_images, args.chunk_size):
                count = min(args.chunk_size, args.num_images - start)
                end = start + count - 1
                chunk_name = f"chunk_{start:05d}_{end:05d}"
                save_dir = output / dataset / f"r{resolution}" / chunk_name
                report_path = save_dir / "report.json"
                provenance_path = save_dir / "ood_provenance.json"
                expected_paths = selected_images[dataset][start : start + count]
                action_seed = int(args.action_seed_base) + start
                expected_provenance = {
                    "format_version": 1,
                    "dataset": dataset,
                    "resolution": resolution,
                    "start_index": start,
                    "num_samples": count,
                    "measurement_seed": MEASUREMENT_SEED,
                    "action_seed": action_seed,
                    "num_masks": NUM_MASKS,
                    "mask_design": MASK_DESIGN,
                    "snr_db": SNR_DB,
                    "max_iters": MAX_ITERS,
                    "stochastic_eval_actions": True,
                    "artifact_hashes": artifact_hashes,
                    "source_sha256": code_hashes,
                    "dataset_bank_sha256": dataset_bank_hashes[dataset],
                    "image_paths": [path.as_posix() for path in expected_paths],
                }
                command = [
                    python.as_posix(),
                    seeded_launcher.as_posix(),
                    "--action-seed", str(action_seed),
                    "--data-dir", data_dirs[dataset].as_posix(),
                    "--split", "validation",
                    "--save-dir", save_dir.as_posix(),
                    "--image-size", str(resolution),
                    "--max-samples", str(count),
                    "--start-index", str(start),
                    "--eval-batch-size", "1",
                    "--device", "cuda",
                    "--precision", "32",
                    "--seed", str(MEASUREMENT_SEED),
                    "--snr-db", str(SNR_DB),
                    "--num-masks", str(NUM_MASKS),
                    "--mask-design", MASK_DESIGN,
                    "--max-iters", str(MAX_ITERS),
                    "--checkpoint", checkpoint.as_posix(),
                    "--learned-action-checkpoint", learned_checkpoint.as_posix(),
                    "--deep-prior-pretrained", drunet.as_posix(),
                    "--eval-only",
                    "--stochastic-eval-actions",
                    "--no-save-figures",
                    "--init", args.init,
                ]
                chunk_record = condition_record["chunks"].setdefault(chunk_name, {})
                chunk_record["command"] = shlex.join(command)
                if not args.force and chunk_complete(
                    report_path,
                    start,
                    count,
                    resolution,
                    data_dirs[dataset],
                    expected_paths,
                    provenance_path,
                    expected_provenance,
                ):
                    chunk_record["status"] = "complete"
                    chunk_record["report"] = report_path.as_posix()
                    print(f"[skip] {condition}/{chunk_name}")
                    write_manifest(manifest_path, manifest)
                    continue
                if args.dry_run:
                    chunk_record["status"] = "planned"
                    print(shlex.join(command))
                    write_manifest(manifest_path, manifest)
                    continue

                save_dir.mkdir(parents=True, exist_ok=True)
                chunk_record["status"] = "running"
                chunk_record["started_utc"] = datetime.now(timezone.utc).isoformat()
                write_manifest(manifest_path, manifest)
                print(f"[run] {condition}/{chunk_name}", flush=True)
                result = subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=False)
                chunk_record["returncode"] = result.returncode
                chunk_record["finished_utc"] = datetime.now(timezone.utc).isoformat()
                if result.returncode == 0 and report_path.is_file():
                    provenance_path.write_text(
                        json.dumps(expected_provenance, indent=2) + "\n",
                        encoding="utf-8",
                    )
                if result.returncode != 0 or not chunk_complete(
                    report_path,
                    start,
                    count,
                    resolution,
                    data_dirs[dataset],
                    expected_paths,
                    provenance_path,
                    expected_provenance,
                ):
                    chunk_record["status"] = "failed"
                    write_manifest(manifest_path, manifest)
                    raise RuntimeError(
                        f"Failed or incomplete condition {condition}/{chunk_name}; "
                        "rerun the same command to resume."
                    )
                chunk_record["status"] = "complete"
                chunk_record["report"] = report_path.as_posix()
                write_manifest(manifest_path, manifest)

    if not args.dry_run:
        summarize = [
            python.as_posix(),
            (PROJECT_ROOT / "ood" / "summarize_ood.py").as_posix(),
            "--root", output.as_posix(),
            "--expected-n", str(args.num_images),
        ]
        subprocess.run(summarize, cwd=PROJECT_ROOT, check=True)
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
