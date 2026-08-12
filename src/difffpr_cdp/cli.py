"""Command-line runner for the frozen DiffFPR-CDP Table-2 protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from importlib.resources import files
from pathlib import Path
from typing import Any

import torch
import numpy as np
from PIL import Image, __version__ as pillow_version

from .config import DiffFPRCDPConfig
from .metrics import measurement_residual, phase_aligned_psnr, relative_error
from .model import sha256_file, verify_checkpoint
from .operator import make_uniform_phase_operator, observe
from .reconstructor import DiffFPRCDPReconstructor


RESOURCE_PACKAGE = "difffpr_cdp.resources"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
CSV_FIELDS = [
    "sample_index",
    "image_path",
    "measurement_seed",
    "diffusion_seed",
    "phase_psnr_db",
    "relative_error_phase_aligned",
    "measurement_residual",
    "runtime_sec",
    "diffusion_steps",
    "denoiser_evaluations",
    "inner_raar_steps",
    "forward_calls",
    "adjoint_calls",
    "operator_evaluations",
    "sampling_mode",
]


def load_frozen_protocol() -> dict[str, Any]:
    resource = files(RESOURCE_PACKAGE).joinpath("table2_column1.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def load_evaluation_manifest() -> list[dict[str, str]]:
    resource = files(RESOURCE_PACKAGE).joinpath("evaluation_bank_sha256.csv")
    with resource.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 500:
        raise RuntimeError("The packaged evaluation manifest must contain 500 rows.")
    return rows


TABLE2_BANK_SHA256 = str(
    load_frozen_protocol()["dataset"]["canonical_bank_sha256"]
)


def diffusion_seed(base_seed: int, sample_index: int) -> int:
    return int(
        (1_000_003 * base_seed + 10_000_019 * sample_index + 97) % (2**63 - 1)
    )


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows({name: row[name] for name in CSV_FIELDS} for row in rows)
    temporary.replace(path)


def list_images(data_dir: Path) -> list[Path]:
    split = data_dir.expanduser().resolve() / "validation"
    if not split.is_dir():
        raise FileNotFoundError(f"Expected FFHQ validation directory: {split}")
    paths = sorted(
        path
        for path in split.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No images found in {split}")
    return paths


def selected_images(data_dir: Path, start: int, count: int) -> list[Path]:
    paths = list_images(data_dir)
    chosen = paths[start : start + count]
    if len(chosen) != count:
        raise ValueError(f"Requested {count} images at index {start}; found {len(chosen)}.")
    return chosen


def canonical_bank_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        label = f"data/ffhq256/validation/{path.name}"
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def verify_evaluation_files(paths: list[Path], start_index: int) -> None:
    manifest = load_evaluation_manifest()
    stop_index = start_index + len(paths)
    if stop_index > len(manifest):
        raise ValueError(
            "Bank verification is defined only for validation indices 0:500. "
            "Use --skip-bank-verification only for a deliberately different bank."
        )
    for offset, (path, expected) in enumerate(
        zip(paths, manifest[start_index:stop_index])
    ):
        sample_index = start_index + offset
        if path.name != expected["filename"]:
            raise ValueError(
                f"FFHQ filename mismatch at index {sample_index}: expected "
                f"{expected['filename']}, observed {path.name}."
            )
        observed_hash = sha256_file(path)
        if observed_hash != expected["sha256"]:
            raise ValueError(
                f"FFHQ content mismatch for {path.name}: expected "
                f"{expected['sha256']}, observed {observed_hash}."
            )


def load_phase_object(
    path: Path,
    image_size: int,
    device: torch.device,
) -> torch.Tensor:
    with Image.open(path) as source:
        image = source.convert("L")
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.Resampling.BICUBIC)
    pixels = torch.tensor(list(image.getdata()), dtype=torch.float32, device=device)
    phase = 2.0 * math.pi * (pixels.reshape(1, -1) / 255.0) - math.pi
    return torch.exp(1j * phase).to(torch.complex64)


def protocol(
    args: argparse.Namespace,
    bank_hash: str,
    bank_verified: bool = True,
) -> dict[str, Any]:
    frozen = load_frozen_protocol()
    return {
        "frozen_protocol": frozen,
        "execution": {
            "dataset_range": [
                int(args.start_index),
                int(args.start_index + args.num_samples),
            ],
            "num_images": int(args.num_samples),
            "selected_bank_sha256": bank_hash,
            "per_file_hashes_verified": bool(bank_verified),
            "device": str(torch.device(args.device)),
            "dtype": "float32",
            "complex_dtype": "complex64",
        },
    }


def load_completed(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    parsed: list[dict[str, Any]] = []
    for row in rows:
        parsed.append(
            {
                "sample_index": int(row["sample_index"]),
                "image_path": row["image_path"],
                "measurement_seed": int(row["measurement_seed"]),
                "diffusion_seed": int(row["diffusion_seed"]),
                "phase_psnr_db": float(row["phase_psnr_db"]),
                "relative_error_phase_aligned": float(row["relative_error_phase_aligned"]),
                "measurement_residual": float(row["measurement_residual"]),
                "runtime_sec": float(row["runtime_sec"]),
                "diffusion_steps": int(row["diffusion_steps"]),
                "denoiser_evaluations": int(row["denoiser_evaluations"]),
                "inner_raar_steps": int(row["inner_raar_steps"]),
                "forward_calls": int(row["forward_calls"]),
                "adjoint_calls": int(row["adjoint_calls"]),
                "operator_evaluations": int(row["operator_evaluations"]),
                "sampling_mode": row["sampling_mode"],
            }
        )
    return parsed


def validate_completed(
    rows: list[dict[str, Any]],
    paths: list[Path],
    start_index: int,
) -> None:
    """Reject a partial CSV that does not belong to this exact run."""

    if len(rows) > len(paths):
        raise RuntimeError("per_sample.csv has more rows than the requested run.")
    expected_indices = list(range(start_index, start_index + len(rows)))
    if [int(row["sample_index"]) for row in rows] != expected_indices:
        raise RuntimeError("Existing per_sample.csv is not an ordered protocol prefix.")
    for offset, row in enumerate(rows):
        sample_index = start_index + offset
        expected = {
            "image_path": f"validation/{paths[offset].name}",
            "measurement_seed": sample_index,
            "diffusion_seed": diffusion_seed(0, sample_index),
            "diffusion_steps": 1000,
            "denoiser_evaluations": 1000,
            "inner_raar_steps": 1,
            "forward_calls": 1000,
            "adjoint_calls": 1000,
            "operator_evaluations": 2000,
            "sampling_mode": "released_code_ddpm",
        }
        for key, value in expected.items():
            if row[key] != value:
                raise RuntimeError(
                    f"Existing row {sample_index} has invalid {key}: "
                    f"expected {value!r}, observed {row[key]!r}."
                )
        for key in (
            "phase_psnr_db",
            "relative_error_phase_aligned",
            "measurement_residual",
            "runtime_sec",
        ):
            value = float(row[key])
            if not math.isfinite(value) or (key == "runtime_sec" and value < 0.0):
                raise RuntimeError(
                    f"Existing row {sample_index} has invalid {key}={value!r}."
                )


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    psnr = [float(row["phase_psnr_db"]) for row in rows]
    runtime = [float(row["runtime_sec"]) for row in rows]
    return {
        "num_images": len(rows),
        "phase_psnr_db_mean": statistics.mean(psnr),
        "phase_psnr_db_population_sd": statistics.pstdev(psnr) if len(psnr) > 1 else 0.0,
        "runtime_sec_mean": statistics.mean(runtime),
        "runtime_sec_population_sd": statistics.pstdev(runtime) if len(runtime) > 1 else 0.0,
        "denoiser_evaluations_per_image": 1000,
        "forward_calls_per_image": 1000,
        "adjoint_calls_per_image": 1000,
        "operator_evaluations_per_image": 2000,
        "failures_below_20_db": sum(value < 20.0 for value in psnr),
    }


def runtime_environment(device: torch.device) -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pillow": pillow_version,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        ),
    }


def build_report(
    frozen_protocol: dict[str, Any],
    checkpoint_hash: str,
    environment: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "protocol": frozen_protocol,
        "checkpoint_sha256": checkpoint_hash,
        "environment": environment,
        "timing_scope": (
            "reconstruction only; model loading, observation synthesis, endpoint "
            "metrics, and serialization are excluded"
        ),
        "summary": summary(rows),
        "rows": rows,
    }


def run(args: argparse.Namespace) -> None:
    if args.start_index < 0 or args.num_samples < 1:
        raise ValueError("start-index must be nonnegative and num-samples must be positive.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    checkpoint_path = args.checkpoint.expanduser().resolve()
    paths = selected_images(args.data_dir, args.start_index, args.num_samples)
    bank_hash = canonical_bank_hash(paths)
    exact_table2 = args.start_index == 0 and args.num_samples == 500
    bank_verified = not args.skip_bank_verification
    if bank_verified:
        verify_evaluation_files(paths, args.start_index)
        if exact_table2 and bank_hash != TABLE2_BANK_SHA256:
            raise ValueError(
                "FFHQ Table-2 bank mismatch: expected "
                f"{TABLE2_BANK_SHA256}, observed {bank_hash}."
            )
    frozen_protocol = protocol(args, bank_hash, bank_verified)
    checkpoint_hash = verify_checkpoint(checkpoint_path)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = output_dir / "protocol.json"
    if protocol_path.is_file():
        observed = json.loads(protocol_path.read_text(encoding="utf-8"))
        if observed != frozen_protocol:
            raise RuntimeError("Output directory contains a different protocol.")
    else:
        write_json(protocol_path, frozen_protocol)

    csv_path = output_dir / "per_sample.csv"
    rows = load_completed(csv_path)
    validate_completed(rows, paths, args.start_index)
    environment = runtime_environment(device)
    environment_path = output_dir / "environment.json"
    if environment_path.is_file():
        recorded_environment = json.loads(environment_path.read_text(encoding="utf-8"))
        if recorded_environment != environment and rows:
            raise RuntimeError(
                "Cannot resume timed rows under a different software or hardware "
                "environment. Use a new output directory."
            )
        if not rows and recorded_environment != environment:
            write_json(environment_path, environment)
    else:
        write_json(environment_path, environment)
    if len(rows) == args.num_samples:
        report = build_report(frozen_protocol, checkpoint_hash, environment, rows)
        write_json(output_dir / "report.json", report)
        write_json(
            output_dir / "progress.json",
            {"status": "complete", "completed": len(rows), "total": args.num_samples},
        )
        print(json.dumps(report["summary"], indent=2))
        return

    cfg = DiffFPRCDPConfig(checkpoint=str(checkpoint_path), device=str(device))
    operator, masks = make_uniform_phase_operator(256, 1, 0, device)
    torch.save({"masks": masks.cpu(), "base_seed": 0}, output_dir / "operator_masks.pt")
    reconstructor = DiffFPRCDPReconstructor()
    reconstructor.prepare(cfg)

    for path, sample_index in zip(
        paths[len(rows) :],
        range(args.start_index + len(rows), args.start_index + args.num_samples),
    ):
        x_true = load_phase_object(path, 256, device)
        measurement_seed = sample_index
        y = observe(x_true, operator, 30.0, measurement_seed)
        run_seed = diffusion_seed(0, sample_index)

        def progress(info: dict[str, Any]) -> None:
            iteration = int(info["iteration"])
            if iteration == 1 or iteration % 100 == 0 or iteration == 1000:
                print(
                    f"[sample {sample_index:05d}] "
                    f"step {iteration:04d}/1000 t={int(info['timestep']):03d}",
                    flush=True,
                )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        x_hat = reconstructor.reconstruct(y, operator, cfg, run_seed, progress)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        row = {
            "sample_index": sample_index,
            "image_path": f"validation/{path.name}",
            "measurement_seed": measurement_seed,
            "diffusion_seed": run_seed,
            "phase_psnr_db": phase_aligned_psnr(x_hat, x_true),
            "relative_error_phase_aligned": relative_error(x_hat, x_true, cfg.eps),
            "measurement_residual": measurement_residual(x_hat, y, operator, cfg.eps),
            "runtime_sec": elapsed,
            "diffusion_steps": 1000,
            "denoiser_evaluations": 1000,
            "inner_raar_steps": 1,
            "forward_calls": 1000,
            "adjoint_calls": 1000,
            "operator_evaluations": 2000,
            "sampling_mode": "released_code_ddpm",
        }
        rows.append(row)
        write_csv(csv_path, rows)
        write_json(
            output_dir / "progress.json",
            {
                "status": "running",
                "completed": len(rows),
                "total": args.num_samples,
                "latest": row,
            },
        )
        print(f"[sample {sample_index:05d}] PSNR={row['phase_psnr_db']:.2f} dB")

    report = build_report(frozen_protocol, checkpoint_hash, environment, rows)
    write_json(output_dir / "report.json", report)
    write_json(
        output_dir / "progress.json",
        {"status": "complete", "completed": len(rows), "total": args.num_samples},
    )
    print(json.dumps(report["summary"], indent=2))


def print_protocol(_: argparse.Namespace) -> None:
    print(json.dumps(load_frozen_protocol(), indent=2))


def verify(args: argparse.Namespace) -> None:
    print(f"OK {verify_checkpoint(args.checkpoint)}  {args.checkpoint}")


def verify_data(args: argparse.Namespace) -> None:
    paths = selected_images(args.data_dir, 0, 500)
    verify_evaluation_files(paths, 0)
    observed = canonical_bank_hash(paths)
    if observed != TABLE2_BANK_SHA256:
        raise ValueError(
            f"Evaluation-bank hash mismatch: expected {TABLE2_BANK_SHA256}, "
            f"observed {observed}."
        )
    print(f"OK {observed}  {args.data_dir.expanduser().resolve() / 'validation'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="Run or resume the evaluation.")
    run_parser.add_argument("--data-dir", type=Path, required=True)
    run_parser.add_argument("--checkpoint", type=Path, required=True)
    run_parser.add_argument("--output-dir", type=Path, default=Path("outputs/table2_column1"))
    run_parser.add_argument("--start-index", type=int, default=0)
    run_parser.add_argument("--num-samples", type=int, default=500)
    run_parser.add_argument("--device", default="cuda")
    run_parser.add_argument("--skip-bank-verification", action="store_true")
    run_parser.set_defaults(func=run)
    verify_parser = commands.add_parser("verify-checkpoint")
    verify_parser.add_argument("checkpoint", type=Path)
    verify_parser.set_defaults(func=verify)
    data_parser = commands.add_parser("verify-data")
    data_parser.add_argument("data_dir", type=Path)
    data_parser.set_defaults(func=verify_data)
    protocol_parser = commands.add_parser("show-protocol")
    protocol_parser.set_defaults(func=print_protocol)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)
