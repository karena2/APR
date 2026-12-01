#!/usr/bin/env python3
"""Run every Table-2 baseline on the frozen 20-image ImageNet OOD bank.

The runner changes only the evaluation dataset.  Sensing parameters and
method-specific settings are the one-snapshot, uniform-phase, 30 dB settings
documented in Appendix C of the submitted paper.  Trainable checkpoints remain
frozen; no ImageNet tuning or training is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_SIZE = 256
NUM_MASKS = 1
MASK_DESIGN = "uniform_phase"
SNR_DB = 30.0
MEASUREMENT_SEED = 0
DEFAULT_NUM_IMAGES = 20
DEFAULT_CHUNK_SIZE = 5


@dataclass(frozen=True)
class Method:
    method_id: str
    label: str
    script: str
    fidelity: str
    args: tuple[str, ...]
    checkpoint: str | None = None
    transfer_checkpoint: bool = False
    restrict_fixed_masks: bool = False


COMMON_BREGMAN = (
    "--init",
    "bregman_spectral",
    "--init-bregman-divergence",
    "l2",
    "--init-bregman-tail",
    "upper",
    "--init-bregman-keep-frac",
    "0.5",
)


METHODS: tuple[Method, ...] = (
    Method(
        "pap",
        "PAP",
        "baselines/B1A_null_ap.py",
        "Ported",
        ("--max-iters", "600", "--init", "null_init", "--init-null-frac", "0.75", "--init-project"),
    ),
    Method(
        "bregman_pap",
        "Bregman PAP",
        "baselines/B1B_bregman_ap.py",
        "Ported",
        ("--max-iters", "600", *COMMON_BREGMAN),
    ),
    Method(
        "twf",
        "TWF-inspired",
        "baselines/B2A_twf.py",
        "Adapted",
        (
            "--max-iters",
            "600",
            "--step-size",
            "0.002",
            "--amplitude-flow-gamma",
            "0.01",
            "--init",
            "truncated_spectral",
        ),
    ),
    Method(
        "bregman_twf",
        "Bregman TWF-inspired",
        "baselines/B2B_bregman_twf.py",
        "Adapted",
        (
            "--max-iters",
            "600",
            "--step-size",
            "0.002",
            "--amplitude-flow-gamma",
            "0.01",
            *COMMON_BREGMAN,
        ),
    ),
    Method(
        "raf",
        "RAF-update CDP",
        "baselines/B3A_spectral_raf.py",
        "Adapted",
        ("--max-iters", "600", "--step-size", "0.25", "--init", "truncated_spectral"),
    ),
    Method(
        "bregman_raf",
        "Bregman RAF-update CDP",
        "baselines/B3B_bregman_raf.py",
        "Adapted",
        ("--max-iters", "600", "--step-size", "0.25", *COMMON_BREGMAN),
    ),
    Method(
        "robust_admm",
        "Robust ADMM CDP",
        "baselines/B4A_robust_tv.py",
        "Adapted",
        (
            "--max-iters",
            "600",
            "--admm-rho",
            "0.1",
            "--robust-loss",
            "huber",
            "--robust-delta",
            "0.02",
            "--init",
            "truncated_spectral",
        ),
    ),
    Method(
        "bregman_robust_admm",
        "Bregman robust ADMM CDP",
        "baselines/B4B_bregman_robust_tv.py",
        "Adapted",
        (
            "--max-iters",
            "600",
            "--admm-rho",
            "0.1",
            "--robust-loss",
            "huber",
            "--robust-delta",
            "0.02",
            *COMMON_BREGMAN,
        ),
    ),
    Method(
        "phasemax",
        "PhaseMax-style",
        "baselines/B5A_phasemax.py",
        "Adapted control",
        (
            "--max-iters",
            "600",
            "--step-size",
            "0.1",
            "--phasemax-step",
            "0.1",
            "--init",
            "truncated_spectral",
        ),
    ),
    Method(
        "bregman_phasemax",
        "Bregman PhaseMax-style",
        "baselines/B5B_bregman_phasemax.py",
        "Adapted control",
        ("--max-iters", "600", "--step-size", "0.1", "--phasemax-step", "0.1", *COMMON_BREGMAN),
    ),
    Method(
        "difffpr",
        "DiffFPR-style RAAR",
        "baselines/B6_difffpr.py",
        "Local CDP adaptation",
        (
            "--max-iters",
            "600",
            "--raar-beta",
            "0.75",
            "--prior-strength",
            "0.0",
            "--deep-prior-pretrained",
            "none",
            "--no-auto-download-pretrained",
        ),
    ),
    Method(
        "online_red",
        "Online-RED-style CDP",
        "baselines/B7A_on_red.py",
        "Original-project adaptation",
        (
            "--max-iters",
            "600",
            "--step-size",
            "0.2",
            "--prior-strength",
            "0.0",
            "--deep-prior-pretrained",
            "none",
            "--init",
            "truncated_spectral",
        ),
    ),
    Method(
        "bregman_online_red",
        "Bregman Online-RED-style CDP",
        "baselines/B7B_bregman_on_red.py",
        "Original-project adaptation",
        (
            "--max-iters",
            "600",
            "--step-size",
            "0.2",
            "--prior-strength",
            "0.0",
            "--deep-prior-pretrained",
            "none",
            *COMMON_BREGMAN,
        ),
    ),
    Method(
        "upr_irwf",
        "UPR-IRWF-style unrolled RAF",
        "baselines/B8A_unrolled_raf.py",
        "Custom learned adaptation",
        ("--num-layers", "12", "--init", "truncated_spectral", "--eval-only", "--eval-batch-size", "1"),
        "runs/baselines/B8A_unrolled_raf/checkpoint.pt",
        True,
    ),
    Method(
        "bregman_upr_irwf",
        "Bregman UPR-IRWF-style",
        "baselines/B8B_bregman_unrolled_raf.py",
        "Custom learned adaptation",
        ("--num-layers", "12", *COMMON_BREGMAN, "--eval-only", "--eval-batch-size", "1"),
        "runs/baselines/B8B_bregman_unrolled_raf/checkpoint.pt",
        True,
    ),
    Method(
        "unrolled_ncaf",
        "Unrolled NCAF-style fixed-mask CDP",
        "baselines/B9A_unrolled_mask_pr.py",
        "Custom learned adaptation",
        ("--num-layers", "10", "--init", "truncated_spectral", "--eval-only", "--eval-batch-size", "1"),
        "runs/baselines/olds/B9A_fixed_mask_unrolled_pr/checkpoint.pt",
        True,
        True,
    ),
    Method(
        "bregman_unrolled_ncaf",
        "Bregman Unrolled NCAF-style",
        "baselines/B9B_bregman_unrolled_mask_pr.py",
        "Custom learned adaptation",
        ("--num-layers", "10", *COMMON_BREGMAN, "--eval-only", "--eval-batch-size", "1"),
        "runs/baselines/olds/B9B_bregman_fixed_mask_unrolled_pr/checkpoint.pt",
        True,
        True,
    ),
    Method(
        "hionet_ap",
        "HIONet-style AP",
        "baselines/B10A_hionet_ap.py",
        "Custom learned adaptation",
        ("--num-layers", "12", "--init", "truncated_spectral", "--eval-only", "--eval-batch-size", "1"),
        "runs/baselines/B10A_hionet_ap/checkpoint.pt",
        True,
    ),
    Method(
        "bregman_hionet_ap",
        "Bregman HIONet-style AP",
        "baselines/B10B_bregman_hionet_ap.py",
        "Custom learned adaptation",
        ("--num-layers", "12", *COMMON_BREGMAN, "--eval-only", "--eval-batch-size", "1"),
        "runs/baselines/B10B_bregman_hionet_ap/checkpoint.pt",
        True,
    ),
    Method(
        "tfpnp",
        "TFPnP-inspired proximal",
        "baselines/B11A_tfpnp.py",
        "Surrogate-policy adaptation",
        (
            "--max-episode-steps",
            "120",
            "--action-pack",
            "5",
            "--min-iters",
            "600",
            "--denoiser",
            "gaussian_phase",
            "--init",
            "truncated_spectral",
        ),
    ),
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--imagenet-dir", type=Path, default=Path("data/ood_imagenet100"))
    result.add_argument("--output", type=Path, default=Path("runs/ood/baselines/imagenet20"))
    result.add_argument("--apr-root", type=Path, default=Path("runs/ood/b12/minimal"))
    result.add_argument("--num-images", type=int, default=DEFAULT_NUM_IMAGES)
    result.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    result.add_argument("--gpu", default="0")
    result.add_argument("--python", type=Path, default=Path(sys.executable))
    result.add_argument("--methods", nargs="*", choices=[method.method_id for method in METHODS])
    result.add_argument("--dry-run", action="store_true")
    result.add_argument("--force", action="store_true")
    result.add_argument("--allow-cpu", action="store_true")
    return result


def absolute(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validation_images(data_dir: Path) -> list[Path]:
    split_dirs = [path for path in (data_dir / "validation", data_dir / "val", data_dir / "test") if path.is_dir()]
    if not split_dirs:
        raise FileNotFoundError(f"No validation/, val/, or test/ split under {data_dir}.")
    return sorted(
        path
        for split_dir in split_dirs
        for path in split_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def image_bank_hash(paths: Sequence[Path]) -> str:
    """Hash image identities and bytes without machine-specific root paths."""

    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(sha256_file(path).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_transfer_checkpoint(method: Method, output: Path) -> tuple[Path, dict[str, object]]:
    """Make the checkpoint metadata compatible with frozen L=1 evaluation.

    Learned parameters are unchanged.  For the fixed-mask model, L=1 is the
    first mask of its frozen L=4 bank.  With seed zero this is exactly the mask
    generated by every other method in this protocol.
    """

    if not method.checkpoint:
        raise ValueError(f"{method.method_id} has no checkpoint.")
    source = absolute(Path(method.checkpoint))
    if not source.is_file():
        raise FileNotFoundError(f"Missing frozen checkpoint: {source}")
    destination = output / "_transfer_checkpoints" / f"{method.method_id}.pt"
    parent_hash = sha256_file(source)

    import torch

    payload = torch.load(source, map_location="cpu", weights_only=False)
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict) or not isinstance(metadata.get("config"), dict):
        raise ValueError(f"Checkpoint lacks auditable config metadata: {source}")
    payload["metadata"] = dict(metadata)
    payload["metadata"]["config"] = dict(metadata["config"])
    saved_masks = int(payload["metadata"]["config"].get("num_masks", -1))
    if saved_masks < NUM_MASKS:
        raise ValueError(f"{source} has only {saved_masks} masks.")
    payload["metadata"]["config"]["num_masks"] = NUM_MASKS

    state = payload.get("model")
    if method.restrict_fixed_masks:
        if not isinstance(state, dict) or "fixed_mask_phase" not in state:
            raise ValueError(f"Fixed-mask checkpoint has no fixed_mask_phase: {source}")
        phase = state["fixed_mask_phase"]
        if int(phase.shape[0]) < NUM_MASKS:
            raise ValueError(f"Invalid fixed mask bank in {source}: {tuple(phase.shape)}")
        payload["model"] = dict(state)
        payload["model"]["fixed_mask_phase"] = phase[:NUM_MASKS].clone()

    payload["metadata"]["ood_transfer"] = {
        "parent_checkpoint": source.as_posix(),
        "parent_sha256": parent_hash,
        "learned_parameters_changed": False,
        "config_change": {"num_masks": [saved_masks, NUM_MASKS]},
        "fixed_mask_rule": "first frozen mask only" if method.restrict_fixed_masks else "operator-independent learned weights",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    return destination, {
        "source": source.as_posix(),
        "source_sha256": parent_hash,
        "derived": destination.as_posix(),
        "derived_sha256": sha256_file(destination),
        "saved_num_masks": saved_masks,
        "evaluation_num_masks": NUM_MASKS,
        "fixed_mask_rule": payload["metadata"]["ood_transfer"]["fixed_mask_rule"],
    }


def report_complete(report_path: Path, expected_paths: Sequence[Path], start: int, count: int) -> bool:
    if not report_path.is_file():
        return False
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rows = report["rows"]
        config = report["config"]
        return (
            len(rows) == count
            and [int(row["sample_index"]) for row in rows] == list(range(start, start + count))
            and [str(row["image_path"]) for row in rows] == [path.as_posix() for path in expected_paths]
            and int(config["image_size"]) == IMAGE_SIZE
            and int(config["num_masks"]) == NUM_MASKS
            and str(config.get("mask_design", config.get("mask_type"))) == MASK_DESIGN
            and float(config["snr_db"]) == SNR_DB
            and int(config["seed"]) == MEASUREMENT_SEED
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def main() -> None:
    args = parser().parse_args()
    if args.num_images <= 0 or args.chunk_size <= 0:
        raise ValueError("--num-images and --chunk-size must be positive.")
    if args.num_images != DEFAULT_NUM_IMAGES:
        raise ValueError("The reviewer protocol is frozen at exactly 20 ImageNet images.")

    data_dir = absolute(args.imagenet_dir)
    output = absolute(args.output)
    apr_root = absolute(args.apr_root)
    python = args.python.expanduser().resolve()
    images = validation_images(data_dir)
    if len(images) < args.num_images:
        raise ValueError(f"Need {args.num_images} ImageNet images; found {len(images)}.")
    selected = images[: args.num_images]

    subset_manifest = data_dir / "subset_manifest.json"
    if not subset_manifest.is_file():
        raise FileNotFoundError(f"Missing ImageNet subset manifest: {subset_manifest}")
    subset = json.loads(subset_manifest.read_text(encoding="utf-8"))
    if int(subset.get("num_distinct_classes", 0)) < args.num_images:
        raise ValueError("The frozen bank must contain at least 20 distinct ImageNet classes.")

    requested = set(args.methods or [method.method_id for method in METHODS])
    methods = [method for method in METHODS if method.method_id in requested]
    source_paths = {Path(__file__).relative_to(PROJECT_ROOT)}
    source_paths.add(Path("ood/summarize_imagenet_baselines.py"))
    for method in methods:
        source_paths.add(Path(method.script))
    source_hashes = {
        path.as_posix(): sha256_file(PROJECT_ROOT / path)
        for path in sorted(source_paths)
        if (PROJECT_ROOT / path).is_file()
    }

    checkpoint_paths: dict[str, Path] = {}
    checkpoint_provenance: dict[str, object] = {}
    for method in methods:
        if not method.checkpoint:
            continue
        if method.transfer_checkpoint:
            checkpoint, provenance = prepare_transfer_checkpoint(method, output)
        else:
            checkpoint = absolute(Path(method.checkpoint))
            provenance = {"source": checkpoint.as_posix(), "source_sha256": sha256_file(checkpoint)}
        checkpoint_paths[method.method_id] = checkpoint
        checkpoint_provenance[method.method_id] = provenance

    manifest_path = output / "run_manifest.json"
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "Frozen Table-2 baselines; ImageNet-1K content OOD only; no ImageNet tuning or training",
        "dataset": data_dir.as_posix(),
        "subset_manifest": subset_manifest.as_posix(),
        "num_images": args.num_images,
        "num_distinct_classes": args.num_images,
        "image_paths": [path.as_posix() for path in selected],
        "image_sha256": [sha256_file(path) for path in selected],
        "image_bank_sha256": image_bank_hash(selected),
        "image_size": IMAGE_SIZE,
        "num_masks": NUM_MASKS,
        "mask_design": MASK_DESIGN,
        "snr_db": SNR_DB,
        "measurement_seed": MEASUREMENT_SEED,
        "apr_reference_root": apr_root.as_posix(),
        "source_sha256": source_hashes,
        "checkpoint_provenance": checkpoint_provenance,
        "methods": {},
    }
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous_names = [
            Path(str(path)).name for path in previous.get("image_paths", [])
        ]
        current_names = [path.name for path in selected]
        previous_image_hashes = previous.get("image_sha256")
        same_names = previous_names == current_names
        same_bytes = (
            previous_image_hashes == manifest["image_sha256"]
            if isinstance(previous_image_hashes, list)
            else True
        )
        if not same_names or not same_bytes:
            raise RuntimeError(
                "Refusing to resume with a different ImageNet image bank "
                "(image names or content hashes differ)."
            )
        manifest["created_utc"] = previous.get("created_utc", manifest["created_utc"])
        manifest["methods"] = previous.get("methods", {})
    write_json(manifest_path, manifest)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    compat = (PROJECT_ROOT / "ood" / "reporting_compat").as_posix()
    env["PYTHONPATH"] = compat + os.pathsep + env.get("PYTHONPATH", "")
    if not args.dry_run and not args.allow_cpu:
        probe = subprocess.run(
            [
                python.as_posix(),
                "-c",
                "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))",
            ],
            cwd=PROJECT_ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        if probe.returncode:
            raise RuntimeError(f"CUDA preflight failed: {(probe.stderr or probe.stdout).strip()}")
        print(f"CUDA preflight: {probe.stdout.strip()}")

    for method in methods:
        method_record = manifest["methods"].setdefault(
            method.method_id,
            {
                "label": method.label,
                "fidelity": method.fidelity,
                "script": method.script,
                "chunks": {},
            },
        )
        for start in range(0, args.num_images, args.chunk_size):
            count = min(args.chunk_size, args.num_images - start)
            end = start + count - 1
            chunk_name = f"chunk_{start:05d}_{end:05d}"
            save_dir = output / method.method_id / chunk_name
            report_path = save_dir / "report.json"
            expected_paths = selected[start : start + count]
            command = [
                python.as_posix(),
                (PROJECT_ROOT / method.script).as_posix(),
                "--data-dir",
                data_dir.as_posix(),
                "--split",
                "validation",
                "--save-dir",
                save_dir.as_posix(),
                "--image-size",
                str(IMAGE_SIZE),
                "--num-masks",
                str(NUM_MASKS),
                "--mask-design",
                MASK_DESIGN,
                "--max-samples",
                str(count),
                "--start-index",
                str(start),
                "--seed",
                str(MEASUREMENT_SEED),
                "--precision",
                "32",
                "--device",
                "cuda",
                "--snr-db",
                str(SNR_DB),
                "--no-save-figures",
                *method.args,
            ]
            if method.method_id in checkpoint_paths:
                command.extend(["--checkpoint", checkpoint_paths[method.method_id].as_posix()])

            chunk_record = method_record["chunks"].setdefault(chunk_name, {})
            chunk_record["command"] = shlex.join(command)
            if not args.force and report_complete(report_path, expected_paths, start, count):
                chunk_record["status"] = "complete"
                chunk_record["report"] = report_path.as_posix()
                print(f"[skip] {method.method_id}/{chunk_name}")
                write_json(manifest_path, manifest)
                continue
            if args.dry_run:
                chunk_record["status"] = "planned"
                print(shlex.join(command))
                write_json(manifest_path, manifest)
                continue

            save_dir.mkdir(parents=True, exist_ok=True)
            chunk_record["status"] = "running"
            chunk_record["started_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(manifest_path, manifest)
            print(f"[run] {method.method_id}/{chunk_name}", flush=True)
            result = subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=False)
            chunk_record["returncode"] = result.returncode
            chunk_record["finished_utc"] = datetime.now(timezone.utc).isoformat()
            if result.returncode or not report_complete(report_path, expected_paths, start, count):
                chunk_record["status"] = "failed"
                write_json(manifest_path, manifest)
                raise RuntimeError(
                    f"Failed or incomplete {method.method_id}/{chunk_name}; rerun the same command to resume."
                )
            chunk_record["status"] = "complete"
            chunk_record["report"] = report_path.as_posix()
            write_json(manifest_path, manifest)

    if not args.dry_run and len(methods) == len(METHODS):
        subprocess.run(
            [
                python.as_posix(),
                (PROJECT_ROOT / "ood" / "summarize_imagenet_baselines.py").as_posix(),
                "--root",
                output.as_posix(),
                "--apr-root",
                apr_root.as_posix(),
                "--expected-n",
                str(args.num_images),
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
