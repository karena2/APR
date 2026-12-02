from __future__ import annotations

import math

import torch

from blocks.likelihoods.base import LIKELIHOOD_REGISTRY, Likelihood
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator


@LIKELIHOOD_REGISTRY.register("amplitude")
class AmplitudeLikelihood(Likelihood):
    name = "amplitude"

    def _target_amplitude(self, y: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(y.clamp_min(0.0))

    def _confidence(self, y: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        y_pos = y.clamp_min(0.0)
        snr_db = cfg.snr_db
        if snr_db is not None and snr_db > 0.0 and math.isfinite(float(snr_db)):
            noise_power = y.detach().square().mean().clamp_min(eps) / (10.0 ** (float(snr_db) / 10.0))
            noise_floor = torch.sqrt(noise_power).to(dtype=y.dtype, device=y.device)
        else:
            noise_floor = 0.01 * y_pos.detach().mean().clamp_min(eps)
        return (y_pos / (y_pos + noise_floor + eps)).clamp(min=0.05, max=1.0)

    def loss(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        field_amp = operator.field(x).abs()
        residual = field_amp - self._target_amplitude(y)
        weight = self._confidence(y, cfg)
        return 0.5 * (weight * residual.square()).mean()

    def gradient(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        field = operator.field(x)
        field_amp = field.abs()
        direction = field / field_amp.clamp_min(eps)
        residual = field_amp - self._target_amplitude(y)
        score = self._confidence(y, cfg) * residual
        return operator.field_adjoint(score.to(operator.cdtype) * direction)

    def prox_field(self, field: torch.Tensor, y: torch.Tensor, rho: float, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        target_amp = self._target_amplitude(y)
        weight = self._confidence(y, cfg)
        field_amp = field.abs()
        direction = field / field_amp.clamp_min(eps)
        amplitude = (weight * target_amp + float(rho) * field_amp) / (weight + float(rho))
        return amplitude.to(field.real.dtype) * direction
