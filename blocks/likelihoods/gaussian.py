from __future__ import annotations

import math

import torch

from blocks.likelihoods.base import LIKELIHOOD_REGISTRY, Likelihood
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator


@LIKELIHOOD_REGISTRY.register("gaussian")
class GaussianIntensityLikelihood(Likelihood):
    name = "gaussian"

    def _variance(self, y: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        configured = max(float(cfg.gaussian_noise_var), eps)
        if abs(configured - 1.0) > 1e-12:
            return torch.as_tensor(configured, dtype=y.dtype, device=y.device)

        snr_db = cfg.snr_db
        if snr_db is not None and snr_db > 0.0 and math.isfinite(float(snr_db)):
            signal_power = y.detach().square().mean().clamp_min(eps)
            return (signal_power / (10.0 ** (float(snr_db) / 10.0))).clamp_min(eps)

        signal_scale = y.detach().square().mean().clamp_min(eps)
        return (configured * signal_scale).clamp_min(eps)

    def _prox_derivative(
        self,
        amplitude: torch.Tensor,
        field_amp: torch.Tensor,
        y: torch.Tensor,
        rho: float,
        variance: torch.Tensor,
    ) -> torch.Tensor:
        return 2.0 * amplitude * (amplitude.square() - y) / variance + rho * (amplitude - field_amp)

    def loss(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        residual = operator.intensity(x) - y
        return 0.5 * residual.square().mean() / self._variance(y, cfg)

    def gradient(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        residual = operator.intensity(x) - y
        return 0.5 * operator.intensity_vjp(x, residual / self._variance(y, cfg))

    def prox_field(self, field: torch.Tensor, y: torch.Tensor, rho: float, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        variance = self._variance(y, cfg)
        field_amp = field.abs()
        direction = field / field_amp.clamp_min(eps)
        rho = float(rho)

        high = torch.maximum(field_amp, torch.sqrt(y.clamp_min(0.0) + eps)).clamp_min(eps)
        for _ in range(4):
            needs_expand = self._prox_derivative(high, field_amp, y, rho, variance) <= 0.0
            high = torch.where(needs_expand, 2.0 * high + eps, high)

        low = torch.zeros_like(high)
        for _ in range(max(int(cfg.gaussian_prox_iters), 16)):
            mid = 0.5 * (low + high)
            deriv = self._prox_derivative(mid, field_amp, y, rho, variance)
            high = torch.where(deriv > 0.0, mid, high)
            low = torch.where(deriv > 0.0, low, mid)

        amplitude = 0.5 * (low + high)

        return amplitude.to(field.real.dtype) * direction
