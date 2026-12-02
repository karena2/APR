from __future__ import annotations

import torch

from blocks.priors.base import PRIOR_REGISTRY, Prior
from config.schema import CDPConfig
from utils.prior_repr import complex_to_prior_representation, prior_representation_to_complex


def _forward_grad(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    grad_x = torch.roll(u, shifts=-1, dims=-1) - u
    grad_y = torch.roll(u, shifts=-1, dims=-2) - u
    return grad_x, grad_y


def _negative_adjoint(px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    return (px - torch.roll(px, shifts=1, dims=-1)) + (py - torch.roll(py, shifts=1, dims=-2))


def _rof_tv_denoise_channels(f: torch.Tensor, weight: float, iterations: int) -> torch.Tensor:
    if weight <= 0.0 or iterations <= 0:
        return f

    u = f
    u_bar = u
    px = torch.zeros_like(f)
    py = torch.zeros_like(f)
    tau = 0.25
    sigma = 0.25
    theta = 1.0

    for _ in range(iterations):
        grad_x, grad_y = _forward_grad(u_bar)
        px_next = px + sigma * grad_x
        py_next = py + sigma * grad_y
        dual_norm = torch.sqrt(px_next.square() + py_next.square()).clamp_min(1.0)
        px_next = px_next / dual_norm
        py_next = py_next / dual_norm

        u_prev = u
        fidelity = u + tau * _negative_adjoint(px_next, py_next)
        u = (fidelity + tau * f / weight) / (1.0 + tau / weight)
        u_bar = u + theta * (u - u_prev)
        px, py = px_next, py_next
    return u


@PRIOR_REGISTRY.register("tv_legacy")
class TVLegacyPrior(Prior):
    """ROF-style total variation prior applied channelwise to a phase representation."""

    name = "tv_legacy"

    def apply(self, x, cfg: CDPConfig):
        strength = float(cfg.prior_strength)
        if strength <= 0.0:
            return x
        domain = str(cfg.prior_domain)
        rep = complex_to_prior_representation(x, domain)
        rep_denoised = _rof_tv_denoise_channels(rep, strength, int(cfg.tv_iters))
        return prior_representation_to_complex(rep_denoised, domain, x.dtype)
