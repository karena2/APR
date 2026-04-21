from __future__ import annotations

import torch

from cdp_pr.blocks.likelihoods.base import LIKELIHOOD_REGISTRY, Likelihood
from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator


@LIKELIHOOD_REGISTRY.register("poisson")
class PoissonLikelihood(Likelihood):
    name = "poisson"

    def loss(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        intensity = operator.intensity(x).clamp_min(float(cfg.poisson_eps))
        return (intensity - y * torch.log(intensity)).mean()

    def gradient(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        intensity = operator.intensity(x).clamp_min(float(cfg.poisson_eps))
        residual = 1.0 - (y / intensity)
        return 0.5 * operator.intensity_vjp(x, residual)

    def prox_field(self, field: torch.Tensor, y: torch.Tensor, rho: float, cfg: CDPConfig) -> torch.Tensor:
        del cfg
        amplitude_q = field.abs()
        direction = field / (amplitude_q + 1e-8)
        a = (rho * amplitude_q + torch.sqrt((rho * amplitude_q) ** 2 + 8.0 * (rho + 2.0) * y.clamp_min(0.0))) / (2.0 * (rho + 2.0))
        return a.to(field.real.dtype) * direction
