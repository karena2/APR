from __future__ import annotations

import torch

from cdp_pr.blocks.likelihoods.base import LIKELIHOOD_REGISTRY, Likelihood
from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator


@LIKELIHOOD_REGISTRY.register("amplitude_l2")
class AmplitudeL2Likelihood(Likelihood):
    name = "amplitude_l2"

    def loss(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        obs = operator.observe(x, y, cfg.eps)
        return 0.5 * obs.residual_amplitude.square().mean()

    def gradient(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        obs = operator.observe(x, y, cfg.eps)
        return operator.field_adjoint(obs.residual_amplitude.to(operator.cdtype) * obs.direction)

    def prox_field(self, field: torch.Tensor, y: torch.Tensor, rho: float, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        target_amp = torch.sqrt(y.clamp_min(0.0) + eps)
        direction = field / (field.abs() + eps)
        amplitude = (target_amp + rho * field.abs()) / (1.0 + rho)
        return amplitude.to(field.real.dtype) * direction
