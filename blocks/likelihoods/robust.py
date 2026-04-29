from __future__ import annotations

import math

import torch

from blocks.likelihoods.base import LIKELIHOOD_REGISTRY, Likelihood
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator


@LIKELIHOOD_REGISTRY.register("robust")
class RobustAmplitudeLikelihood(Likelihood):
    name = "robust"

    def _mode(self, cfg: CDPConfig) -> str:
        mode = str(cfg.robust_loss).lower()
        if mode not in {"huber", "lad"}:
            raise ValueError(f"Unsupported robust loss '{cfg.robust_loss}'. Use 'huber' or 'lad'.")
        return mode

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

    def _delta(self, residual: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
        configured = max(float(cfg.robust_delta), float(cfg.eps))
        if abs(configured - 0.05) > 1e-12:
            return torch.as_tensor(configured, dtype=residual.dtype, device=residual.device)
        centered = residual.detach() - residual.detach().median()
        mad = centered.abs().median()
        adaptive = (1.5 * 1.4826 * mad).clamp_min(configured)
        return adaptive.to(dtype=residual.dtype, device=residual.device)

    def loss(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        residual = operator.field(x).abs() - self._target_amplitude(y)
        abs_res = residual.abs()
        weight = self._confidence(y, cfg)
        if self._mode(cfg) == "lad":
            return (weight * abs_res).mean()
        delta = self._delta(residual, cfg)
        quad = torch.minimum(abs_res, delta)
        lin = abs_res - quad
        return (weight * (0.5 * quad.square() + delta * lin)).mean()

    def gradient(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        field = operator.field(x)
        field_amp = field.abs()
        direction = field / field_amp.clamp_min(eps)
        residual = field_amp - self._target_amplitude(y)
        if self._mode(cfg) == "lad":
            score = torch.sign(residual)
        else:
            delta = self._delta(residual, cfg)
            score = torch.clamp(residual, min=-delta, max=delta)
        score = self._confidence(y, cfg) * score
        return operator.field_adjoint(score.to(operator.cdtype) * direction)

    def prox_field(self, field: torch.Tensor, y: torch.Tensor, rho: float, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        target_amp = self._target_amplitude(y)
        weight = self._confidence(y, cfg)
        field_amp = field.abs()
        direction = field / field_amp.clamp_min(eps)
        lam = weight / max(float(rho), eps)
        residual = field_amp - target_amp
        if self._mode(cfg) == "lad":
            prox_residual = torch.sign(residual) * (residual.abs() - lam).clamp_min(0.0)
        else:
            delta = self._delta(residual, cfg)
            threshold = (1.0 + lam) * delta
            prox_residual = torch.where(
                residual.abs() <= threshold,
                residual / (1.0 + lam),
                residual - lam * delta * torch.sign(residual),
            )
        amplitude = (target_amp + prox_residual).clamp_min(0.0)
        return amplitude.to(field.real.dtype) * direction
