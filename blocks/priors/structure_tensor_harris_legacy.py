from __future__ import annotations

import torch
import torch.nn.functional as F

from blocks.priors.base import PRIOR_REGISTRY, Prior
from config.schema import CDPConfig
from utils.prior_repr import complex_to_prior_representation, prior_representation_to_complex


def _finite_differences(channel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    grad_x = torch.zeros_like(channel)
    grad_y = torch.zeros_like(channel)
    grad_x[..., :-1, :] = channel[..., 1:, :] - channel[..., :-1, :]
    grad_y[..., :, :-1] = channel[..., :, 1:] - channel[..., :, :-1]
    return grad_x, grad_y


def _box_filter(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    kernel_size = max(int(kernel_size), 1)
    if kernel_size == 1:
        return x
    pad = kernel_size // 2
    return F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)


def _harris_weight(phase: torch.Tensor, kernel_size: int, kappa: float, eps: float) -> torch.Tensor:
    gx, gy = _finite_differences(phase)
    jxx = _box_filter(gx.square(), kernel_size)
    jyy = _box_filter(gy.square(), kernel_size)
    jxy = _box_filter(gx * gy, kernel_size)
    det = jxx * jyy - jxy.square()
    trace = (jxx + jyy).clamp_min(eps)
    response = det - kappa * trace.square()
    response = response - response.amin(dim=(-2, -1), keepdim=True)
    response = response / response.amax(dim=(-2, -1), keepdim=True).clamp_min(eps)
    return torch.sigmoid(8.0 * (response - 0.5))


@PRIOR_REGISTRY.register("structure_tensor_harris_legacy")
class StructureTensorHarrisLegacyPrior(Prior):
    name = "structure_tensor_harris_legacy"

    def apply(self, x, cfg: CDPConfig):
        strength = float(cfg.prior_strength)
        if strength <= 0.0:
            return x

        domain = str(cfg.prior_domain)
        if domain != "phase":
            raise ValueError(
                f"structure_tensor_harris_legacy currently expects prior_domain='phase', got '{domain}'."
            )

        rep = complex_to_prior_representation(x, domain)
        phase = rep[:, 0:1]
        kernel_size = max(int(cfg.init_truncated_kernel_size), 3)
        if kernel_size % 2 == 0:
            kernel_size += 1
        smooth = _box_filter(phase, kernel_size)
        corner_weight = _harris_weight(phase, kernel_size=kernel_size, kappa=0.04, eps=float(cfg.eps))
        blend = min(max(strength, 0.0), 0.12)
        phase_out = (1.0 - blend * corner_weight) * phase + blend * corner_weight * smooth
        rep_out = phase_out.to(rep.dtype)
        return prior_representation_to_complex(rep_out, domain, x.dtype)
