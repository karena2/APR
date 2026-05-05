from __future__ import annotations

import math
import os
from pathlib import Path

import torch
from PIL import Image

from core.operator_cdp import CDPOperator
from utils.common import gen_random_gaussian_masks

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MASK_DESIGNS = ("gaussian", "uniform_phase", "binary_j")


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def relative_error(x: torch.Tensor, x_true: torch.Tensor, eps: float) -> float:
    num = torch.linalg.norm(x - x_true)
    den = torch.linalg.norm(x_true).clamp_min(eps)
    return float((num / den).item())


def amplitude_error(x: torch.Tensor, x_true: torch.Tensor, eps: float) -> float:
    num = torch.linalg.norm(x.abs() - x_true.abs())
    den = torch.linalg.norm(x_true.abs()).clamp_min(eps)
    return float((num / den).item())


def measurement_residual(x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, eps: float) -> float:
    residual = operator.intensity(x) - y
    num = torch.linalg.norm(residual)
    den = torch.linalg.norm(y).clamp_min(eps)
    return float((num / den).item())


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
        masks = gen_random_gaussian_masks(rng=rng, n=image_size, snapshots=num_masks, dtype=dtype, device=device)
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
        raise ValueError(f"Unknown mask_design={mask_design!r}. Expected one of {MASK_DESIGNS}.")
    operator = CDPOperator(masks=masks, dtype=dtype, cdtype=cdtype, device=device, normalize=True)
    return operator, masks


def observe_cdp(x_true: torch.Tensor, operator: CDPOperator, snr_db: float, seed: int) -> torch.Tensor:
    rng = torch.Generator(device=x_true.device) if x_true.is_cuda else torch.Generator()
    rng.manual_seed(int(seed))
    return operator.measure(x_true, snr_db=snr_db, rng=rng)


def list_images(data_dir: Path, split: str) -> list[Path]:
    if not data_dir.exists():
        parent = data_dir.parent
        visible = []
        if parent.exists():
            visible = sorted(path.name for path in parent.iterdir() if path.is_dir())
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}. "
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
                "Expected ffhq256 to contain train/ and validation/."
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


def load_phase_object(image_path: Path, image_size: int, cdtype: torch.dtype, device: torch.device):
    image = Image.open(image_path).convert("L")
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.BICUBIC)
    pixels = torch.as_tensor(list(image.getdata()), dtype=torch.float32, device=device)
    gray = pixels.reshape(1, image_size * image_size) / 255.0
    phase = (2.0 * math.pi * gray) - math.pi
    return torch.exp(1j * phase).to(dtype=cdtype), gray


def load_phase_batch(
    image_paths: list[Path],
    image_size: int,
    cdtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    xs = []
    grays = []
    for image_path in image_paths:
        x, gray = load_phase_object(image_path, image_size, cdtype, device)
        xs.append(x)
        grays.append(gray)
    return torch.cat(xs, dim=0), torch.cat(grays, dim=0)


def observe_cdp_batch(
    x_true: torch.Tensor,
    operator: CDPOperator,
    snr_db: float,
    first_seed: int,
) -> torch.Tensor:
    observations = []
    for offset in range(x_true.shape[0]):
        observations.append(observe_cdp(x_true[offset : offset + 1], operator, snr_db, first_seed + offset))
    return torch.cat(observations, dim=0)


def wrap_to_pi(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x + math.pi, 2.0 * math.pi) - math.pi


def branch_aligned_phase_display(
    x_hat_aligned: torch.Tensor,
    x_true: torch.Tensor,
    gt_gray: torch.Tensor,
    image_size: int,
) -> torch.Tensor:
    err = wrap_to_pi(torch.angle(x_hat_aligned) - torch.angle(x_true))
    gt_phase = (2.0 * math.pi * gt_gray) - math.pi
    display_gray = (gt_phase + err + math.pi) / (2.0 * math.pi)
    return display_gray.reshape(image_size, image_size).detach().cpu().clamp(0.0, 1.0)


def phase_error_image(x_hat_aligned: torch.Tensor, x_true: torch.Tensor, image_size: int) -> torch.Tensor:
    err = wrap_to_pi(torch.angle(x_hat_aligned) - torch.angle(x_true))
    return (err.abs().reshape(image_size, image_size).detach().cpu() / math.pi).clamp(0.0, 1.0)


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


def save_sample_figure(*args, **kwargs):
    x_true = kwargs.get("x_true")
    observation = kwargs.get("observation")
    x_init_aligned = kwargs.get("x_init_aligned")
    x_hat_aligned = kwargs.get("x_hat_aligned")
    gt_gray = kwargs.get("gt_gray")
    row = kwargs.get("row", {})
    output_dir = kwargs.get("output_dir")
    title_prefix = kwargs.get("title_prefix", "baseline")
    image_size = kwargs.get("image_size")

    os.environ.setdefault("MPLCONFIGDIR", str(output_dir.parent / ".matplotlib"))
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    sample_index = int(row.get("sample_index", 0))

    show_init = x_init_aligned is not None
    panel_count = 5 if show_init else 4
    fig_width = 17.0 if show_init else 14.5
    fig, axes = plt.subplots(
        1,
        panel_count + 1,
        figsize=(fig_width, 3.8),
        gridspec_kw={"width_ratios": [1.0] * panel_count + [0.045]},
    )

    panel = 0
    axes[panel].imshow(gt_gray.reshape(image_size, image_size).detach().cpu(), cmap="gray", vmin=0.0, vmax=1.0)
    axes[panel].set_title("GT")
    axes[panel].axis("off")
    panel += 1

    if show_init:
        axes[panel].imshow(
            branch_aligned_phase_display(x_init_aligned, x_true, gt_gray, image_size),
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
        )
        axes[panel].set_title("Init")
        axes[panel].axis("off")
        panel += 1

    axes[panel].imshow(observation_display_image(observation, image_size), cmap="gray", vmin=0.0, vmax=1.0)
    axes[panel].set_title("Observation")
    axes[panel].axis("off")
    panel += 1

    axes[panel].imshow(
        branch_aligned_phase_display(x_hat_aligned, x_true, gt_gray, image_size),
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )
    axes[panel].set_title("Recon")
    axes[panel].axis("off")
    panel += 1

    err_im = axes[panel].imshow(phase_error_image(x_hat_aligned, x_true, image_size), cmap="magma", vmin=0.0, vmax=1.0)
    axes[panel].set_title("phase error")
    axes[panel].axis("off")
    fig.colorbar(err_im, cax=axes[panel + 1])
    axes[panel + 1].axis("off")

    recon_metrics = (
        f"Recon: RE={float(row['rel_error_phase_aligned']):.4f} | "
        f"PSNR={float(row['phase_psnr_db']):.2f} dB | "
        f"RRy={float(row['measurement_residual']):.4f}"
    )
    title_lines = [title_prefix]
    if show_init:
        title_lines.append(
            f"Init: RE={float(row['init_rel_error_phase_aligned']):.4f} | "
            f"PSNR={float(row['init_phase_psnr_db']):.2f} dB | "
            f"RRy={float(row['init_measurement_residual']):.4f}"
        )
    title_lines.append(recon_metrics)

    fig.suptitle("\n".join(title_lines), fontsize=11)
    fig.tight_layout()
    output_path = output_dir / f"sample_{sample_index:06d}.png"
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return output_path.as_posix()
