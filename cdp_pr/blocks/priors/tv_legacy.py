from __future__ import annotations

import torch

from cdp_pr.blocks.priors.base import PRIOR_REGISTRY, Prior
from cdp_pr.config.schema import CDPConfig
from cdp_pr.utils.prior_repr import complex_to_prior_representation, prior_representation_to_complex


def _tv_denoise_channel(channel: torch.Tensor, weight: float, n_iters: int) -> torch.Tensor:
    if weight <= 0.0:
        return channel

    tau = 0.25
    px = torch.zeros_like(channel)
    py = torch.zeros_like(channel)
    u = channel.clone()

    for _ in range(max(1, n_iters)):
        div_p = torch.zeros_like(channel)
        div_p[..., :-1, :] += px[..., :-1, :]
        div_p[..., 1:, :] -= px[..., :-1, :]
        div_p[..., :, :-1] += py[..., :, :-1]
        div_p[..., :, 1:] -= py[..., :, :-1]
        u = channel - weight * div_p

        grad_x = torch.zeros_like(channel)
        grad_y = torch.zeros_like(channel)
        grad_x[..., :-1, :] = u[..., 1:, :] - u[..., :-1, :]
        grad_y[..., :, :-1] = u[..., :, 1:] - u[..., :, :-1]

        denom = 1.0 + (tau / max(weight, 1e-8)) * torch.sqrt(grad_x.square() + grad_y.square())
        px = (px + (tau / max(weight, 1e-8)) * grad_x) / denom
        py = (py + (tau / max(weight, 1e-8)) * grad_y) / denom

    div_p = torch.zeros_like(channel)
    div_p[..., :-1, :] += px[..., :-1, :]
    div_p[..., 1:, :] -= px[..., :-1, :]
    div_p[..., :, :-1] += py[..., :, :-1]
    div_p[..., :, 1:] -= py[..., :, :-1]
    return channel - weight * div_p


@PRIOR_REGISTRY.register("tv_legacy")
class TVLegacyPrior(Prior):
    name = "tv_legacy"

    def apply(self, x, cfg: CDPConfig):
        strength = float(cfg.prior_strength)
        if strength <= 0.0:
            return x

        rep = complex_to_prior_representation(x, str(cfg.prior_domain))
        denoised_channels = [
            _tv_denoise_channel(rep[:, c : c + 1], weight=strength, n_iters=int(cfg.tv_iters))
            for c in range(rep.shape[1])
        ]
        rep_out = torch.cat(denoised_channels, dim=1)
        return prior_representation_to_complex(rep_out, str(cfg.prior_domain), x.dtype)
