from __future__ import annotations

import math

import torch

from utils.common import global_phase_psnr


def compute_global_phase_psnr(x: torch.Tensor, x_true: torch.Tensor) -> float:
    return float(global_phase_psnr(xh=x, xt=x_true, reduce="mean"))


def align_to_ground_truth(x: torch.Tensor, x_true: torch.Tensor) -> torch.Tensor:
    _, aligned, _ = global_phase_psnr(
        xh=x,
        xt=x_true,
        reduce="mean",
        return_aligned=True,
        return_error=True,
    )
    return aligned


def phase_image(x: torch.Tensor, image_size: int) -> torch.Tensor:
    phase = torch.angle(x.reshape(image_size, image_size)).detach().cpu()
    return ((phase + math.pi) / (2.0 * math.pi)).clamp(0.0, 1.0)
