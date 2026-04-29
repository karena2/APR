from __future__ import annotations

from pathlib import Path

import torch

from core.operator_cdp import CDPOperator
from utils.artifacts import save_reconstruction_plot
from utils.common import gen_random_gaussian_masks
from utils.data import load_phase_sample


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
) -> tuple[CDPOperator, torch.Tensor]:
    rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    rng.manual_seed(int(seed))
    masks = gen_random_gaussian_masks(rng=rng, n=image_size, snapshots=num_masks, dtype=dtype, device=device)
    operator = CDPOperator(masks=masks, dtype=dtype, cdtype=cdtype, device=device, normalize=True)
    return operator, masks


def observe_cdp(x_true: torch.Tensor, operator: CDPOperator, snr_db: float, seed: int) -> torch.Tensor:
    rng = torch.Generator(device=x_true.device) if x_true.is_cuda else torch.Generator()
    rng.manual_seed(int(seed))
    return operator.measure(x_true, snr_db=snr_db, rng=rng)


def list_images(data_dir: Path, split: str) -> list[Path]:
    del data_dir, split
    return [Path(f"sample_{idx:06d}.png") for idx in range(100_000)]


def load_phase_object(image_path: Path, image_size: int, cdtype: torch.dtype, device: torch.device):
    stem = image_path.stem
    sample_index = int(stem.split("_")[-1])
    sample, label_name = load_phase_sample(
        dataset_name="STL10",
        data_dir="/home/enmartz/Datasets",
        image_size=image_size,
        split="test",
        sample_index=sample_index,
        batch_size=1,
        cdtype=cdtype,
    )
    return sample.to(device=device, dtype=cdtype), label_name


def save_sample_figure(*args, **kwargs):
    x_true = kwargs.get("x_true")
    x_hat_aligned = kwargs.get("x_hat_aligned")
    row = kwargs.get("row", {})
    output_dir = kwargs.get("output_dir")
    title_prefix = kwargs.get("title_prefix", "baseline")
    image_size = kwargs.get("image_size")
    path = output_dir / f"{title_prefix.lower().replace(' ', '_')}_{int(row.get('sample_index', 0)):06d}.png"
    return save_reconstruction_plot(
        x_true=x_true,
        x_init=x_hat_aligned,
        x_hat=x_hat_aligned,
        image_size=image_size,
        path=path,
        title=title_prefix,
    )
