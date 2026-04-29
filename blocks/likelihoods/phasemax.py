from __future__ import annotations

import torch

from blocks.likelihoods.base import LIKELIHOOD_REGISTRY, Likelihood
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator


@LIKELIHOOD_REGISTRY.register("phasemax")
class PhaseMaxLikelihood(Likelihood):
    name = "phasemax"

    def _target_amplitude(self, y: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(y.clamp_min(0.0))

    def loss(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        field_amp = operator.field(x).abs()
        violation = (field_amp - self._target_amplitude(y)).clamp_min(0.0)
        return violation.square().mean()

    def gradient(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        field = operator.field(x)
        field_amp = field.abs()
        direction = field / field_amp.clamp_min(eps)
        violation = (field_amp - self._target_amplitude(y)).clamp_min(0.0)
        return operator.field_adjoint(violation.to(operator.cdtype) * direction)

    def prox_field(self, field: torch.Tensor, y: torch.Tensor, rho: float, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        field_amp = field.abs()
        direction = field / field_amp.clamp_min(eps)
        target = self._target_amplitude(y)
        projected = torch.minimum(field_amp, target)
        return projected.to(field.real.dtype) * direction
