from __future__ import annotations

import math

import torch

from blocks.likelihoods.base import LIKELIHOOD_REGISTRY, Likelihood
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator


@LIKELIHOOD_REGISTRY.register("poisson_gaussian")
class PoissonGaussianLikelihood(Likelihood):
    name = "poisson_gaussian"

    def _noise_var_from_snr(self, y: torch.Tensor, cfg: CDPConfig) -> torch.Tensor | None:
        snr_db = cfg.snr_db
        if snr_db is None or snr_db <= 0.0 or not math.isfinite(float(snr_db)):
            return None
        signal_power = y.detach().square().mean().clamp_min(float(cfg.eps))
        return (signal_power / (10.0 ** (float(snr_db) / 10.0))).clamp_min(float(cfg.eps))

    def _read_var(self, y: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        configured = max(float(cfg.poisson_gaussian_read_noise_var), eps)
        if abs(configured - 1e-3) > 1e-12:
            return torch.as_tensor(configured, dtype=y.dtype, device=y.device)
        estimated = self._noise_var_from_snr(y, cfg)
        if estimated is not None:
            return estimated
        return torch.as_tensor(configured, dtype=y.dtype, device=y.device)

    def _background(self, cfg: CDPConfig) -> float:
        return float(cfg.poisson_gaussian_background)

    def _shot_scale(self, y: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
        estimated_noise = self._noise_var_from_snr(y, cfg)
        if estimated_noise is None:
            return torch.ones((), dtype=y.dtype, device=y.device)
        mean_level = y.detach().clamp_min(0.0).mean().clamp_min(float(cfg.eps))
        return (estimated_noise / mean_level).clamp_min(float(cfg.eps))

    def _variance_from_mean(self, mean: torch.Tensor, y: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
        return (self._shot_scale(y, cfg) * mean.clamp_min(0.0) + self._read_var(y, cfg)).clamp_min(float(cfg.eps))

    def _loss_from_intensity(self, intensity: torch.Tensor, y: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
        mean = intensity + self._background(cfg)
        variance = self._variance_from_mean(mean, y, cfg)
        residual = mean - y
        return 0.5 * residual.square() / variance + 0.5 * torch.log(variance)

    def _score_from_intensity(self, intensity: torch.Tensor, y: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
        mean = intensity + self._background(cfg)
        shot_scale = self._shot_scale(y, cfg)
        variance = self._variance_from_mean(mean, y, cfg)
        residual = mean - y
        return residual / variance - 0.5 * shot_scale * residual.square() / variance.square() + 0.5 * shot_scale / variance

    def _score_slope_from_intensity(self, intensity: torch.Tensor, y: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
        mean = intensity + self._background(cfg)
        shot_scale = self._shot_scale(y, cfg)
        variance = self._variance_from_mean(mean, y, cfg)
        residual = mean - y
        return (
            (variance - 2.0 * shot_scale * residual - 0.5 * shot_scale.square()) / variance.square()
            + shot_scale.square() * residual.square() / variance.pow(3)
        )

    def _prox_objective(
        self,
        amplitude: torch.Tensor,
        field_amp: torch.Tensor,
        y: torch.Tensor,
        rho: float,
        cfg: CDPConfig,
    ) -> torch.Tensor:
        intensity = amplitude.square().clamp_min(float(cfg.eps))
        return self._loss_from_intensity(intensity, y, cfg) + 0.5 * float(rho) * (amplitude - field_amp).square()

    def loss(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        intensity = operator.intensity(x).clamp_min(float(cfg.eps))
        return self._loss_from_intensity(intensity, y, cfg).mean()

    def gradient(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        intensity = operator.intensity(x).clamp_min(float(cfg.eps))
        return 0.5 * operator.intensity_vjp(x, self._score_from_intensity(intensity, y, cfg))

    def prox_field(self, field: torch.Tensor, y: torch.Tensor, rho: float, cfg: CDPConfig) -> torch.Tensor:
        eps = float(cfg.eps)
        field_amp = field.abs()
        direction = field / field_amp.clamp_min(eps)
        amplitude = field_amp.clone()
        rho = float(rho)
        for _ in range(max(int(cfg.poisson_gaussian_prox_iters), 1)):
            intensity = amplitude.square().clamp_min(eps)
            score = self._score_from_intensity(intensity, y, cfg)
            score_slope = self._score_slope_from_intensity(intensity, y, cfg)
            grad = 2.0 * amplitude * score + rho * (amplitude - field_amp)
            curvature = (rho + (2.0 * score + 4.0 * amplitude.square() * score_slope).abs()).clamp_min(eps)
            current_obj = self._prox_objective(amplitude, field_amp, y, rho, cfg)
            candidate = (amplitude - grad / curvature).clamp_min(0.0)
            candidate_obj = self._prox_objective(candidate, field_amp, y, rho, cfg)
            for _ in range(3):
                reject = candidate_obj > current_obj
                if not bool(reject.any()):
                    break
                candidate = torch.where(reject, 0.5 * (candidate + amplitude), candidate)
                candidate_obj = self._prox_objective(candidate, field_amp, y, rho, cfg)
            amplitude = torch.where(candidate_obj <= current_obj, candidate, amplitude)
        return amplitude.to(field.real.dtype) * direction
