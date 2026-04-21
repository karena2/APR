from __future__ import annotations

import torch

from cdp_pr.blocks.likelihoods.base import LIKELIHOOD_REGISTRY, Likelihood
from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator


@LIKELIHOOD_REGISTRY.register("huber")
class HuberLikelihood(Likelihood):
    name = "huber"

    def loss(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        obs = operator.observe(x, y, cfg.eps)
        abs_res = obs.residual_amplitude.abs()
        delta = float(cfg.huber_delta)
        quad = torch.minimum(abs_res, torch.tensor(delta, dtype=abs_res.dtype, device=abs_res.device))
        lin = abs_res - quad
        return (0.5 * quad.square() + delta * lin).mean()

    def gradient(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        obs = operator.observe(x, y, cfg.eps)
        delta = float(cfg.huber_delta)
        clipped = torch.clamp(obs.residual_amplitude, min=-delta, max=delta)
        return operator.field_adjoint(clipped.to(operator.cdtype) * obs.direction)

    def prox_field(self, field: torch.Tensor, y: torch.Tensor, rho: float, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        delta = float(cfg.huber_delta)
        target_amp = torch.sqrt(y.clamp_min(0.0) + eps)
        amplitude_q = field.abs()
        direction = field / (amplitude_q + eps)
        lam = 1.0 / max(rho, eps)
        shifted = amplitude_q - target_amp
        threshold = (1.0 + lam) * delta
        prox_shifted = torch.where(
            shifted.abs() <= threshold,
            shifted / (1.0 + lam),
            shifted - lam * delta * torch.sign(shifted),
        )
        amplitude = (target_amp + prox_shifted).clamp_min(0.0)
        return amplitude.to(field.real.dtype) * direction
