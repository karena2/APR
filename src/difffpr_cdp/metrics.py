from __future__ import annotations

import math

import torch

from .operator import CDPOperator


def phase_aligned_psnr(x_hat: torch.Tensor, x_true: torch.Tensor) -> float:
    xh = x_hat.reshape(x_hat.shape[0], -1)
    xt = x_true.reshape(x_true.shape[0], -1)
    phase = torch.angle(torch.sum(torch.conj(xt) * xh, dim=1))
    aligned = xh * torch.exp(-1j * phase)[:, None]
    error = torch.remainder(torch.angle(aligned) - torch.angle(xt) + math.pi, 2 * math.pi) - math.pi
    mse = torch.mean(error.square(), dim=1) + 1e-15
    return float((10.0 * torch.log10((math.pi**2) / mse)).mean().item())


def relative_error(x_hat: torch.Tensor, x_true: torch.Tensor, eps: float) -> float:
    phase = torch.angle(torch.sum(torch.conj(x_true) * x_hat, dim=1))
    aligned = x_hat * torch.exp(-1j * phase)[:, None]
    return float(
        (torch.linalg.norm(aligned - x_true) / torch.linalg.norm(x_true).clamp_min(eps)).item()
    )


def measurement_residual(
    x_hat: torch.Tensor,
    y: torch.Tensor,
    operator: CDPOperator,
    eps: float,
) -> float:
    return float(
        (
            torch.linalg.norm(operator.intensity(x_hat) - y)
            / torch.linalg.norm(y).clamp_min(eps)
        ).item()
    )
