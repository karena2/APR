from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev

import torch
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from blocks.init import truncated_spectral as _truncated_spectral  # noqa: F401
from blocks.init.base import INITIALIZER_REGISTRY
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from utils.common import gen_random_gaussian_masks, get_dtypes
from utils.io import write_json
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "B0 clean-observation baseline for coded diffraction phase retrieval: "
            "faces256 grayscale phase-only objects, truncated spectral initialization only, "
            "no iterative solver, configurable measurement noise."
        )
    )
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "all"])
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/B0_truncated_spectral")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default= 4)
    parser.add_argument("--mask-design", type=str, default="uniform_phase", choices=["gaussian", "uniform_phase", "binary_j"])
    parser.add_argument("--max-samples", type=int, default= 4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-project", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init-truncated-spectral-alpha", type=float, default=1.0)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=5)
    parser.add_argument("--init-truncated-sigma", type=float, default=1.25)
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--save-figures", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-reconstructions", action="store_true")
    return parser


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def list_images(data_dir: Path, split: str) -> list[Path]:
    if not data_dir.exists():
        parent = data_dir.parent
        visible = []
        if parent.exists():
            visible = sorted(path.name for path in parent.iterdir() if path.is_dir())
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}. "
            "The Python process cannot see this path. "
            f"Visible directories under {parent}: {visible}"
        )

    if split == "all":
        search_dirs = [data_dir]
    else:
        split_candidates = [data_dir / split]
        if split == "validation":
            split_candidates.extend([data_dir / "val", data_dir / "test"])
        search_dirs = [candidate for candidate in split_candidates if candidate.exists()]
        if not search_dirs:
            raise FileNotFoundError(
                f"Dataset split directory not found under: {data_dir}. "
                "Expected faces256 to contain train/ and validation/."
            )

    paths = [
        path
        for search_dir in search_dirs
        for path in search_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not paths:
        raise FileNotFoundError(f"No image files found under: {data_dir} for split={split}")
    return sorted(paths)


def load_phase_object(
    path: Path,
    image_size: int,
    cdtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map an image to the benchmark's scalar phase-only CDP object."""
    image = Image.open(path).convert("L")
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.BICUBIC)
    pixels = torch.as_tensor(list(image.getdata()), dtype=torch.float32, device=device)
    gray = pixels.reshape(1, image_size * image_size) / 255.0
    phase = (2.0 * math.pi * gray) - math.pi
    return torch.exp(1j * phase).to(dtype=cdtype), gray


def make_operator(
    image_size: int,
    num_masks: int,
    seed: int,
    dtype: torch.dtype,
    cdtype: torch.dtype,
    device: torch.device,
    mask_design: str = "uniform_phase",
) -> tuple[CDPOperator, torch.Tensor]:
    rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    rng.manual_seed(int(seed))
    if mask_design == "gaussian":
        masks = gen_random_gaussian_masks(
            rng=rng,
            n=image_size,
            snapshots=num_masks,
            dtype=dtype,
            device=device,
        )
    elif mask_design == "uniform_phase":
        masks = torch.empty((num_masks, image_size, image_size), dtype=dtype, device=device).uniform_(
            -math.pi, math.pi, generator=rng
        )
    elif mask_design == "binary_j":
        signs = torch.randint(0, 2, (num_masks, image_size, image_size), generator=rng, device=device)
        masks = torch.where(
            signs.bool(),
            torch.full((), math.pi / 2.0, dtype=dtype, device=device),
            torch.full((), -math.pi / 2.0, dtype=dtype, device=device),
        )
    else:
        raise ValueError(f"Unknown mask_design={mask_design!r}.")
    operator = CDPOperator(
        masks=masks,
        dtype=dtype,
        cdtype=cdtype,
        device=device,
        normalize=True,
    )
    return operator, masks


def observe_cdp(
    x_true: torch.Tensor,
    operator: CDPOperator,
    snr_db: float | None,
    seed: int,
) -> torch.Tensor:
    rng = torch.Generator(device=operator.device) if operator.device.type == "cuda" else torch.Generator()
    rng.manual_seed(int(seed))
    return operator.measure(x_true, snr_db=snr_db, rng=rng)


def build_config(args: argparse.Namespace, device: torch.device) -> CDPConfig:
    return CDPConfig(
        init="truncated_spectral",
        solver="none",
        likelihood="none",
        prior="none",
        image_size=args.image_size,
        num_masks=args.num_masks,
        mask_type=args.mask_design,
        max_iters=0,
        init_power_iters=args.init_power_iters,
        init_project=args.init_project,
        init_truncated_spectral_alpha=args.init_truncated_spectral_alpha,
        init_truncated_kernel_size=args.init_truncated_kernel_size,
        init_truncated_sigma=args.init_truncated_sigma,
        eps=args.eps,
        snr_db=args.snr_db,
        seed=args.seed,
        precision=args.precision,
        device=str(device),
        dataset_name="faces256",
        split=args.split,
        batch_size=1,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
    )


def relative_error(x_hat: torch.Tensor, x_true: torch.Tensor, eps: float) -> float:
    x_aligned = align_to_ground_truth(x_hat, x_true)
    num = torch.linalg.norm((x_aligned - x_true).reshape(x_true.shape[0], -1), dim=1)
    den = torch.linalg.norm(x_true.reshape(x_true.shape[0], -1), dim=1).clamp_min(eps)
    return float((num / den).mean().item())


def amplitude_error(x_hat: torch.Tensor, x_true: torch.Tensor, eps: float) -> float:
    num = torch.linalg.norm((x_hat.abs() - x_true.abs()).reshape(x_true.shape[0], -1), dim=1)
    den = torch.linalg.norm(x_true.abs().reshape(x_true.shape[0], -1), dim=1).clamp_min(eps)
    return float((num / den).mean().item())


def measurement_residual(x_hat: torch.Tensor, y: torch.Tensor, operator: CDPOperator, eps: float) -> float:
    pred_amp = operator.field(x_hat).abs()
    meas_amp = torch.sqrt(y.clamp_min(0.0) + eps)
    num = torch.linalg.norm((pred_amp - meas_amp).reshape(y.shape[0], -1), dim=1)
    den = torch.linalg.norm(meas_amp.reshape(y.shape[0], -1), dim=1).clamp_min(eps)
    return float((num / den).mean().item())


def wrap_to_pi(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x + math.pi, 2.0 * math.pi) - math.pi


def normalized_phase_image(x: torch.Tensor, image_size: int) -> torch.Tensor:
    phase = torch.angle(x.reshape(image_size, image_size)).detach().cpu()
    return ((phase + math.pi) / (2.0 * math.pi)).clamp(0.0, 1.0)


def phase_error_image(x_hat_aligned: torch.Tensor, x_true: torch.Tensor, image_size: int) -> torch.Tensor:
    err = wrap_to_pi(torch.angle(x_hat_aligned) - torch.angle(x_true))
    return (err.abs().reshape(image_size, image_size).detach().cpu() / math.pi).clamp(0.0, 1.0)


def branch_aligned_phase_display(
    x_hat_aligned: torch.Tensor,
    x_true: torch.Tensor,
    gt_gray: torch.Tensor,
    image_size: int,
) -> torch.Tensor:
    """Display the estimate on the GT grayscale branch to avoid phase-wrap artifacts."""
    err = wrap_to_pi(torch.angle(x_hat_aligned) - torch.angle(x_true))
    gt_phase = (2.0 * math.pi * gt_gray) - math.pi
    display_gray = (gt_phase + err + math.pi) / (2.0 * math.pi)
    return display_gray.reshape(image_size, image_size).detach().cpu().clamp(0.0, 1.0)


def observation_display_image(observation: torch.Tensor, image_size: int) -> torch.Tensor:
    obs = torch.as_tensor(observation).detach().cpu()
    if obs.numel() == image_size * image_size:
        obs = obs.reshape(image_size, image_size)
    else:
        obs = obs.reshape(-1, image_size, image_size).mean(dim=0)
    obs = torch.sqrt(obs.clamp_min(0.0))
    denom = float(obs.max().item())
    if denom > 0.0:
        obs = obs / denom
    return obs.clamp(0.0, 1.0)


def save_sample_figure(
    x_true: torch.Tensor,
    observation: torch.Tensor,
    x_hat_aligned: torch.Tensor,
    gt_gray: torch.Tensor,
    row: dict[str, object],
    image_size: int,
    output_dir: Path,
    title_prefix: str = "B0 truncated spectral clean",
) -> str | None:
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir.parent / ".matplotlib"))
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    sample_index = int(row["sample_index"])
    fig, axes = plt.subplots(
        1,
        5,
        figsize=(14.5, 3.8),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 0.045]},
    )

    axes[0].imshow(gt_gray.reshape(image_size, image_size).detach().cpu(), cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title("GT")
    axes[0].axis("off")

    axes[1].imshow(
        observation_display_image(observation, image_size),
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )
    axes[1].set_title("Observation")
    axes[1].axis("off")

    axes[2].imshow(
        branch_aligned_phase_display(x_hat_aligned, x_true, gt_gray, image_size),
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )
    axes[2].set_title("B0 Phase")
    axes[2].axis("off")

    err_im = axes[3].imshow(phase_error_image(x_hat_aligned, x_true, image_size), cmap="magma", vmin=0.0, vmax=1.0)
    axes[3].set_title("phase error")
    axes[3].axis("off")
    fig.colorbar(err_im, cax=axes[4])
    axes[4].axis("off")

    fig.suptitle(
        f"{title_prefix} | "
        f"RE={float(row['rel_error_phase_aligned']):.4f} | "
        f"PSNR={float(row['phase_psnr_db']):.2f} dB | "
        f"RRy={float(row['measurement_residual']):.4f}",
        fontsize=11,
    )
    fig.tight_layout()
    output_path = output_dir / f"sample_{sample_index:06d}.png"
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return output_path.as_posix()


def write_rows_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_index",
        "image_path",
        "rel_error_phase_aligned",
        "phase_psnr_db",
        "amplitude_error",
        "measurement_residual",
        "runtime_sec",
        "figure_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    metric_names = [
        "rel_error_phase_aligned",
        "phase_psnr_db",
        "amplitude_error",
        "measurement_residual",
        "runtime_sec",
    ]
    summary: dict[str, object] = {"num_samples": len(rows)}
    for name in metric_names:
        values = [float(row[name]) for row in rows]
        summary[f"{name}_mean"] = float(mean(values))
        summary[f"{name}_std"] = float(pstdev(values)) if len(values) > 1 else 0.0
        summary[f"{name}_min"] = float(min(values))
        summary[f"{name}_max"] = float(max(values))
    return summary


def main() -> None:
    args = build_parser().parse_args()
    device = resolve_device(args.device)
    dtype, cdtype = get_dtypes(args.precision)
    cfg = build_config(args, device)

    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list_images(Path(args.data_dir).expanduser(), args.split)
    selected_paths = image_paths[args.start_index : args.start_index + args.max_samples]
    if not selected_paths:
        raise ValueError(
            f"No samples selected. start-index={args.start_index}, "
            f"max-samples={args.max_samples}, dataset-size={len(image_paths)}."
        )

    operator, masks = make_operator(
        image_size=args.image_size,
        num_masks=args.num_masks,
        seed=args.seed,
        dtype=dtype,
        cdtype=cdtype,
        device=device,
        mask_design=args.mask_design,
    )
    initializer = INITIALIZER_REGISTRY.build("truncated_spectral")
    rows: list[dict[str, object]] = []
    recon_dir = output_dir / "reconstructions"
    figure_dir = output_dir / "figures"
    if args.save_reconstructions:
        recon_dir.mkdir(parents=True, exist_ok=True)
    if args.save_figures:
        figure_dir.mkdir(parents=True, exist_ok=True)

    for sample_index, image_path in enumerate(selected_paths, start=args.start_index):
        x_true, gt_gray = load_phase_object(image_path, args.image_size, cdtype, device)
        y = observe_cdp(x_true, operator, args.snr_db, args.seed + sample_index)

        if device.type == "cuda":
            torch.cuda.synchronize()
        tic = time.perf_counter()
        x_hat = initializer.build(y, operator, cfg)
        if device.type == "cuda":
            torch.cuda.synchronize()
        runtime_sec = time.perf_counter() - tic

        row = {
            "sample_index": int(sample_index),
            "image_path": image_path.as_posix(),
            "rel_error_phase_aligned": relative_error(x_hat, x_true, args.eps),
            "phase_psnr_db": compute_global_phase_psnr(x_hat, x_true),
            "amplitude_error": amplitude_error(x_hat, x_true, args.eps),
            "measurement_residual": measurement_residual(x_hat, y, operator, args.eps),
            "runtime_sec": float(runtime_sec),
            "figure_path": None,
        }

        x_hat_aligned = align_to_ground_truth(x_hat, x_true)
        if args.save_figures:
            row["figure_path"] = save_sample_figure(
                x_true=x_true,
                observation=y,
                x_hat_aligned=x_hat_aligned,
                gt_gray=gt_gray,
                row=row,
                image_size=args.image_size,
                output_dir=figure_dir,
            )
        rows.append(row)

        if args.save_reconstructions:
            torch.save(
                {
                    "x_true": x_true.detach().cpu(),
                    "gt_gray": gt_gray.detach().cpu(),
                    "x_hat": x_hat.detach().cpu(),
                    "x_hat_aligned": x_hat_aligned.detach().cpu(),
                    "y": y.detach().cpu(),
                    "image_path": image_path.as_posix(),
                    "metrics": row,
                },
                recon_dir / f"sample_{sample_index:06d}.pt",
            )

        print(
            f"[B0] {sample_index:06d} "
            f"RE={row['rel_error_phase_aligned']:.6f} "
            f"PSNR={row['phase_psnr_db']:.2f}dB "
            f"RRy={row['measurement_residual']:.6f} "
            f"t={runtime_sec:.3f}s"
        )

    report = {
        "baseline_id": "B0",
        "baseline_name": "truncated_spectral_clean",
        "description": "Truncated spectral initializer only on noisy coded-diffraction observations.",
        "noise_model": "none" if args.snr_db is None or args.snr_db <= 0 else f"gaussian_like_measurement_noise_at_snr_db={args.snr_db}",
        "operator": "coded_diffraction",
        "object_model": {
            "source": "faces256 image",
            "color_policy": "grayscale",
            "complex_object": "phase_only",
            "mapping": "x = exp(1j * (2*pi*I_gray - pi)), I_gray in [0, 1]",
        },
        "config": asdict(cfg),
        "dataset": {
            "path": args.data_dir,
            "split": args.split,
            "num_available_images": len(image_paths),
            "start_index": args.start_index,
            "num_selected_images": len(selected_paths),
        },
        "mask_shape": list(masks.shape),
        "summary": summarize(rows),
        "rows": rows,
    }

    write_json(report, output_dir / "report.json")
    write_rows_csv(rows, output_dir / "per_sample.csv")
    torch.save({"masks": masks.detach().cpu(), "config": asdict(cfg)}, output_dir / "operator_masks.pt")

    print(json.dumps(report["summary"], indent=2))
    print(f"Saved B0 outputs to: {output_dir.as_posix()}")


if __name__ == "__main__":
    main()
