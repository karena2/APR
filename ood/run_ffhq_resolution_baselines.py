#!/usr/bin/env python3
"""Evaluate a frozen, compact baseline panel on paired FFHQ 256/512 grids.

This protocol uses validation images 00000--00019, one uniform-phase CDP mask,
30 dB SNR, and measurement seed zero.  The 512 condition upsamples the same
FFHQ-256 source images, so it tests grid-size transfer rather than native-detail
recovery.  No training or resolution-specific tuning is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from run_imagenet_baselines import (
    IMAGE_SUFFIXES,
    MASK_DESIGN,
    MEASUREMENT_SEED,
    NUM_MASKS,
    PROJECT_ROOT,
    SNR_DB,
    Method,
    absolute,
    image_bank_hash,
    sha256_file,
    validation_images,
    write_json,
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


NUM_IMAGES = 20
CHUNK_SIZE = 5
RESOLUTIONS = (256, 512)
DRUNET_CHECKPOINT = "weights/rebuttal/drunet_deepinv_gray_finetune_26k.pth"


METHODS: tuple[Method, ...] = (
    Method(
        "twf",
        "TWF-inspired",
        "baselines/B2A_twf.py",
        "Adapted classical; frozen R3-selected setting",
        (
            "--max-iters",
            "300",
            "--step-size",
            "0.002",
            "--amplitude-flow-gamma",
            "1.0",
            "--init",
            "truncated_spectral",
        ),
    ),
    Method(
        "online_red_prior",
        "Online-RED-style CDP (DRUNet on)",
        "baselines/B7A_on_red.py",
        "Original-project adaptation; frozen R2-selected setting",
        (
            "--max-iters",
            "25",
            "--step-size",
            "0.2",
            "--prior-strength",
            "0.2",
            "--prior-every",
            "1",
            "--deep-prior-pretrained",
            DRUNET_CHECKPOINT,
            "--init",
            "truncated_spectral",
        ),
    ),
    Method(
        "upr_irwf",
        "Custom unrolled amplitude-flow CDP",
        "baselines/B8A_unrolled_raf.py",
        "Custom learned adaptation; frozen FFHQ-256 checkpoint",
        ("--num-layers", "12", "--init", "truncated_spectral", "--eval-only", "--eval-batch-size", "1"),
        "runs/baselines/B8A_unrolled_raf/checkpoint.pt",
        True,
    ),
    Method(
        "unfolded_ap",
        "Custom unfolded AP + learned proximal",
        "baselines/B10A_hionet_ap.py",
        "Custom learned adaptation; frozen FFHQ-256 checkpoint",
        ("--num-layers", "12", "--init", "truncated_spectral", "--eval-only", "--eval-batch-size", "1"),
        "runs/baselines/B10A_hionet_ap/checkpoint.pt",
        True,
    ),
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--ffhq-dir", type=Path, default=Path("data/ffhq256"))
    result.add_argument("--output", type=Path, default=Path("runs/ood/baselines/ffhq20_resolution"))
    result.add_argument("--apr-root", type=Path, default=Path("runs/ood/b12/minimal"))
    result.add_argument("--num-images", type=int, default=NUM_IMAGES)
    result.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    result.add_argument("--resolutions", type=int, nargs="+", choices=RESOLUTIONS, default=list(RESOLUTIONS))
    result.add_argument("--methods", nargs="*", choices=[method.method_id for method in METHODS])
    result.add_argument("--gpu", default="0")
    result.add_argument("--python", type=Path, default=Path(sys.executable))
    result.add_argument("--dry-run", action="store_true")
    result.add_argument("--preflight-only", action="store_true")
    result.add_argument("--force", action="store_true")
    result.add_argument("--allow-cpu", action="store_true")
    return result


def assert_spatially_portable_state(state: dict[str, object], saved_size: int) -> None:
    """Reject learned tensors tied to the training grid."""

    offenders = []
    for name, value in state.items():
        shape = tuple(getattr(value, "shape", ()))
        if len(shape) >= 2 and shape[-2:] == (saved_size, saved_size):
            offenders.append(f"{name}: {shape}")
    if offenders:
        raise ValueError("Checkpoint has resolution-specific learned tensors: " + "; ".join(offenders))


def prepare_resolution_checkpoint(
    method: Method,
    output: Path,
    resolution: int,
) -> tuple[Path, dict[str, object]]:
    """Change only auditable config metadata; retain every learned tensor."""

    if not method.checkpoint:
        raise ValueError(f"{method.method_id} has no checkpoint")
    source = absolute(Path(method.checkpoint))
    if not source.is_file():
        raise FileNotFoundError(f"Missing frozen checkpoint: {source}")

    import torch

    payload = torch.load(source, map_location="cpu", weights_only=False)
    metadata = payload.get("metadata")
    state = payload.get("model")
    if not isinstance(metadata, dict) or not isinstance(metadata.get("config"), dict):
        raise ValueError(f"Checkpoint lacks auditable config metadata: {source}")
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint lacks a model state: {source}")

    saved = dict(metadata["config"])
    saved_size = int(saved.get("image_size", -1))
    saved_masks = int(saved.get("num_masks", -1))
    if saved_size <= 0 or saved_masks < NUM_MASKS:
        raise ValueError(f"Invalid saved image_size/num_masks in {source}")
    assert_spatially_portable_state(state, saved_size)

    if method.method_id == "upr_irwf":
        from baselines.unrolled_common import UnrolledAmplitudeFlowNet

        model = UnrolledAmplitudeFlowNet(
            image_size=resolution,
            num_layers=12,
            channels=32,
            denoiser_kind="small",
        )
    elif method.method_id == "unfolded_ap":
        from baselines.unrolled_common import HIONetStyleAPNet

        model = HIONetStyleAPNet(
            image_size=resolution,
            num_layers=12,
            channels=32,
            denoiser_kind="small",
        )
    else:
        raise ValueError(f"No resolution-transfer model audit is defined for {method.method_id}")
    model.load_state_dict(state, strict=True)

    payload["metadata"] = dict(metadata)
    payload["metadata"]["config"] = saved.copy()
    payload["metadata"]["config"]["image_size"] = resolution
    payload["metadata"]["config"]["num_masks"] = NUM_MASKS
    payload["metadata"]["ood_resolution_transfer"] = {
        "parent_checkpoint": source.as_posix(),
        "parent_sha256": sha256_file(source),
        "learned_parameters_changed": False,
        "strict_resolution_model_load_passed": True,
        "config_change": {
            "image_size": [saved_size, resolution],
            "num_masks": [saved_masks, NUM_MASKS],
        },
        "scientific_scope": "grid-size transfer from resized FFHQ-256 sources; no native-detail claim",
    }

    destination = output / "_transfer_checkpoints" / f"{method.method_id}_r{resolution}.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    return destination, {
        "source": source.as_posix(),
        "source_sha256": sha256_file(source),
        "derived": destination.as_posix(),
        "derived_sha256": sha256_file(destination),
        "learned_parameters_changed": False,
        "saved_image_size": saved_size,
        "evaluation_image_size": resolution,
        "saved_num_masks": saved_masks,
        "evaluation_num_masks": NUM_MASKS,
    }


def load_apr_rows(apr_root: Path, resolution: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted((apr_root / "ffhq" / f"r{resolution}").glob("chunk_*/report.json")):
        rows.extend(json.loads(path.read_text(encoding="utf-8"))["rows"])
    return sorted(rows, key=lambda row: int(row["sample_index"]))[:NUM_IMAGES]


def verify_apr_reference(apr_root: Path, selected: list[Path]) -> dict[str, object]:
    result: dict[str, object] = {}
    expected_names = [path.name for path in selected]
    for resolution in RESOLUTIONS:
        rows = load_apr_rows(apr_root, resolution)
        if len(rows) != NUM_IMAGES:
            raise RuntimeError(f"APR r{resolution} has {len(rows)}/{NUM_IMAGES} required rows")
        if [Path(str(row["image_path"])).name for row in rows] != expected_names:
            raise RuntimeError(f"APR r{resolution} does not use the frozen FFHQ-20 image bank")
        finite = [row for row in rows if not str(row.get("failure_type", "")).strip()]
        if len(finite) != NUM_IMAGES:
            raise RuntimeError(f"APR r{resolution} has non-successful rows in the first 20 samples")
        result[f"r{resolution}"] = {
            "report_root": (apr_root / "ffhq" / f"r{resolution}").as_posix(),
            "num_rows": len(rows),
            "image_names": expected_names,
        }
    return result


def report_complete(
    report_path: Path,
    expected_paths: list[Path],
    start: int,
    resolution: int,
) -> bool:
    if not report_path.is_file():
        return False
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rows = report["rows"]
        config = report["config"]
        return (
            len(rows) == len(expected_paths)
            and [int(row["sample_index"]) for row in rows] == list(range(start, start + len(expected_paths)))
            and [Path(str(row["image_path"])).name for row in rows] == [path.name for path in expected_paths]
            and int(config["image_size"]) == resolution
            and int(config["num_masks"]) == NUM_MASKS
            and str(config.get("mask_design", config.get("mask_type"))) == MASK_DESIGN
            and float(config["snr_db"]) == SNR_DB
            and int(config["seed"]) == MEASUREMENT_SEED
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def main() -> None:
    args = parser().parse_args()
    if args.num_images != NUM_IMAGES:
        raise ValueError("The reviewer protocol is frozen at exactly 20 FFHQ images")
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")

    data_dir = absolute(args.ffhq_dir)
    output = absolute(args.output)
    apr_root = absolute(args.apr_root)
    python = args.python.expanduser().resolve()
    images = validation_images(data_dir)
    if len(images) < NUM_IMAGES:
        raise ValueError(f"Need {NUM_IMAGES} FFHQ validation images; found {len(images)}")
    selected = images[:NUM_IMAGES]
    apr_reference = verify_apr_reference(apr_root, selected)

    requested = set(args.methods or [method.method_id for method in METHODS])
    methods = [method for method in METHODS if method.method_id in requested]
    resolutions = sorted(set(args.resolutions))

    source_paths = {
        Path(__file__).relative_to(PROJECT_ROOT),
        Path("ood/summarize_ffhq_resolution_baselines.py"),
        Path("baselines/common.py"),
        Path("baselines/unrolled_common.py"),
        *(Path(method.script) for method in methods),
    }
    source_hashes = {
        path.as_posix(): sha256_file(PROJECT_ROOT / path)
        for path in sorted(source_paths)
        if (PROJECT_ROOT / path).is_file()
    }

    checkpoints: dict[tuple[str, int], Path] = {}
    provenance: dict[str, object] = {}
    for method in methods:
        if not method.checkpoint:
            continue
        for resolution in resolutions:
            checkpoint, record = prepare_resolution_checkpoint(method, output, resolution)
            checkpoints[(method.method_id, resolution)] = checkpoint
            provenance[f"{method.method_id}/r{resolution}"] = record

    drunet = absolute(Path(DRUNET_CHECKPOINT))
    if any(method.method_id == "online_red_prior" for method in methods) and not drunet.is_file():
        raise FileNotFoundError(f"Missing frozen DRUNet checkpoint: {drunet}")

    manifest_path = output / "run_manifest.json"
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "Paired FFHQ-20 grid-size transfer; frozen methods; no resolution-specific training or tuning",
        "scientific_scope": "FFHQ-256 sources resized to each grid; not native 512-detail recovery",
        "dataset": data_dir.as_posix(),
        "num_images": NUM_IMAGES,
        "image_paths": [path.as_posix() for path in selected],
        "image_sha256": [sha256_file(path) for path in selected],
        "image_bank_sha256": image_bank_hash(selected),
        "resolutions": resolutions,
        "num_masks": NUM_MASKS,
        "mask_design": MASK_DESIGN,
        "snr_db": SNR_DB,
        "measurement_seed": MEASUREMENT_SEED,
        "apr_reference": apr_reference,
        "source_sha256": source_hashes,
        "checkpoint_provenance": provenance,
        "methods": {},
    }
    protocol_payload = {
        "num_images": NUM_IMAGES,
        "image_bank_sha256": manifest["image_bank_sha256"],
        "resolutions": resolutions,
        "num_masks": NUM_MASKS,
        "mask_design": MASK_DESIGN,
        "snr_db": SNR_DB,
        "measurement_seed": MEASUREMENT_SEED,
        "methods": [asdict(method) for method in methods],
        "source_sha256": source_hashes,
        "checkpoint_source_sha256": {
            key: value["source_sha256"] for key, value in provenance.items()
        },
    }
    manifest["protocol_sha256"] = hashlib.sha256(
        json.dumps(protocol_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        same_names = [Path(str(path)).name for path in previous.get("image_paths", [])] == [path.name for path in selected]
        same_bytes = previous.get("image_sha256") == manifest["image_sha256"]
        if not same_names or not same_bytes:
            raise RuntimeError("Refusing to resume with a different FFHQ image bank")
        previous_protocol = previous.get("protocol_sha256")
        if previous_protocol is not None and previous_protocol != manifest["protocol_sha256"]:
            if any(output.glob("*/r*/chunk_*/report.json")):
                raise RuntimeError("Refusing to resume completed runs with a different frozen protocol or source hash")
            previous = {"created_utc": manifest["created_utc"], "methods": {}}
        manifest["created_utc"] = previous.get("created_utc", manifest["created_utc"])
        manifest["methods"] = previous.get("methods", {})
    write_json(manifest_path, manifest)

    if args.preflight_only:
        print(f"Preflight passed: {len(methods)} methods, resolutions={resolutions}, APR reference=20/20 per grid")
        print(f"Manifest: {manifest_path}")
        return

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    compat = (PROJECT_ROOT / "ood" / "reporting_compat").as_posix()
    env["PYTHONPATH"] = compat + os.pathsep + env.get("PYTHONPATH", "")
    if not args.dry_run and not args.allow_cpu:
        probe = subprocess.run(
            [python.as_posix(), "-c", "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"],
            cwd=PROJECT_ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        if probe.returncode:
            raise RuntimeError(f"CUDA preflight failed: {(probe.stderr or probe.stdout).strip()}")
        print(f"CUDA preflight: {probe.stdout.strip()}")

    for resolution in resolutions:
        for method in methods:
            method_record = manifest["methods"].setdefault(
                method.method_id,
                {"label": method.label, "fidelity": method.fidelity, "script": method.script, "resolutions": {}},
            )
            resolution_record = method_record["resolutions"].setdefault(f"r{resolution}", {"chunks": {}})
            for start in range(0, NUM_IMAGES, args.chunk_size):
                count = min(args.chunk_size, NUM_IMAGES - start)
                end = start + count - 1
                chunk_name = f"chunk_{start:05d}_{end:05d}"
                save_dir = output / method.method_id / f"r{resolution}" / chunk_name
                report_path = save_dir / "report.json"
                expected_paths = selected[start : start + count]
                command = [
                    python.as_posix(),
                    (PROJECT_ROOT / method.script).as_posix(),
                    "--data-dir", data_dir.as_posix(),
                    "--split", "validation",
                    "--save-dir", save_dir.as_posix(),
                    "--image-size", str(resolution),
                    "--num-masks", str(NUM_MASKS),
                    "--mask-design", MASK_DESIGN,
                    "--max-samples", str(count),
                    "--start-index", str(start),
                    "--seed", str(MEASUREMENT_SEED),
                    "--precision", "32",
                    "--device", "cuda",
                    "--snr-db", str(SNR_DB),
                    "--no-save-figures",
                    *method.args,
                ]
                if method.method_id == "online_red_prior":
                    checkpoint_index = command.index(DRUNET_CHECKPOINT)
                    command[checkpoint_index] = drunet.as_posix()
                if (method.method_id, resolution) in checkpoints:
                    command.extend(["--checkpoint", checkpoints[(method.method_id, resolution)].as_posix()])

                chunk = resolution_record["chunks"].setdefault(chunk_name, {})
                chunk["command"] = shlex.join(command)
                if not args.force and report_complete(report_path, expected_paths, start, resolution):
                    chunk.update({"status": "complete", "report": report_path.as_posix()})
                    print(f"[skip] {method.method_id}/r{resolution}/{chunk_name}")
                    write_json(manifest_path, manifest)
                    continue
                if args.dry_run:
                    chunk["status"] = "planned"
                    print(shlex.join(command))
                    write_json(manifest_path, manifest)
                    continue

                save_dir.mkdir(parents=True, exist_ok=True)
                chunk.update({"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
                write_json(manifest_path, manifest)
                print(f"[run] {method.method_id}/r{resolution}/{chunk_name}", flush=True)
                result = subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=False)
                chunk.update({"returncode": result.returncode, "finished_utc": datetime.now(timezone.utc).isoformat()})
                if result.returncode or not report_complete(report_path, expected_paths, start, resolution):
                    chunk["status"] = "failed"
                    write_json(manifest_path, manifest)
                    raise RuntimeError(f"Failed or incomplete {method.method_id}/r{resolution}/{chunk_name}; rerun to resume")
                chunk.update({"status": "complete", "report": report_path.as_posix()})
                write_json(manifest_path, manifest)

    all_requested = len(methods) == len(METHODS) and resolutions == list(RESOLUTIONS)
    if not args.dry_run and all_requested:
        subprocess.run(
            [
                python.as_posix(),
                (PROJECT_ROOT / "ood" / "summarize_ffhq_resolution_baselines.py").as_posix(),
                "--root", output.as_posix(),
                "--apr-root", apr_root.as_posix(),
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
