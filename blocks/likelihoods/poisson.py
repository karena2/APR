from __future__ import annotations

import torch

from blocks.likelihoods.base import LIKELIHOOD_REGISTRY, Likelihood
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator


@LIKELIHOOD_REGISTRY.register("poisson")
class PoissonLikelihood(Likelihood):
    name = "poisson"

    def loss(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        counts = y.clamp_min(0.0)
        intensity = operator.intensity(x).clamp_min(float(cfg.poisson_eps))
        return (intensity - counts * torch.log(intensity)).mean()

    def gradient(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        counts = y.clamp_min(0.0)
        intensity = operator.intensity(x).clamp_min(float(cfg.poisson_eps))
        residual = 1.0 - (counts / intensity)
        return 0.5 * operator.intensity_vjp(x, residual)

    def prox_field(self, field: torch.Tensor, y: torch.Tensor, rho: float, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        amplitude_q = field.abs()
        direction = field / amplitude_q.clamp_min(eps)
        counts = y.clamp_min(0.0)
        a = (rho * amplitude_q + torch.sqrt((rho * amplitude_q) ** 2 + 8.0 * (rho + 2.0) * counts)) / (2.0 * (rho + 2.0))
        return a.to(field.real.dtype) * direction
