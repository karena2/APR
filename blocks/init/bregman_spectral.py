from __future__ import annotations

import math

import torch

from blocks.init.base import INITIALIZER_REGISTRY, Initializer
from blocks.init.truncated_spectral import (
    _apply_gaussian_filter_complex,
    _complex_randn,
    _gaussian_kernel2d,
    _make_generator,
    _normalize_batch_vectors,
    _normalize_spectral_weights,
    _project_unit_modulus,
)
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator


def _bregman_score(y: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
    eps = float(cfg.eps)
    bsz = y.shape[0]
    y_pos = y.clamp_min(0.0)
    y_flat = y_pos.reshape(bsz, -1)
    mean_y = y_flat.mean(dim=1, keepdim=True).clamp_min(eps)
    ratio = ((y_flat + eps) / mean_y).clamp_min(eps)

    divergence = str(cfg.init_bregman_divergence).lower()
    if divergence in {"kl", "poisson", "generalized_kl"}:
        score = ratio * torch.log(ratio) - ratio + 1.0
    elif divergence in {"is", "itakura_saito", "itakura-saito"}:
        score = ratio - torch.log(ratio) - 1.0
    elif divergence in {"l2", "euclidean"}:
        score = 0.5 * (ratio - 1.0).square()
    else:
        raise ValueError(
            "Unknown init_bregman_divergence "
            f"'{cfg.init_bregman_divergence}'. Expected one of "
            "{'kl', 'poisson', 'itakura_saito', 'l2'}."
        )

    tail = str(cfg.init_bregman_tail).lower()
    if tail in {"upper", "high", "bright"}:
        score = torch.where(ratio >= 1.0, score, torch.zeros_like(score))
    elif tail in {"lower", "low", "weak"}:
        score = torch.where(ratio <= 1.0, score, torch.zeros_like(score))
    elif tail in {"two_sided", "two-sided", "both", "all"}:
        pass
    else:
        raise ValueError(
            "Unknown init_bregman_tail "
            f"'{cfg.init_bregman_tail}'. Expected one of "
            "{'upper', 'lower', 'two_sided'}."
        )

    return score.reshape_as(y)


def _clip_and_keep_top_scores(score: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
    bsz = score.shape[0]
    score_flat = score.reshape(bsz, -1).clamp_min(0.0)

    clip_q = min(max(float(cfg.init_bregman_clip_quantile), 0.0), 1.0)
    if clip_q < 1.0:
        cap = torch.quantile(score_flat, q=clip_q, dim=1, keepdim=True)
        score_flat = torch.minimum(score_flat, cap)

    keep_frac = min(max(float(cfg.init_bregman_keep_frac), 0.0), 1.0)
    if keep_frac < 1.0:
        keep = max(1, min(score_flat.shape[1], int(math.ceil(keep_frac * score_flat.shape[1]))))
        idx = torch.topk(score_flat, k=keep, dim=1, largest=True, sorted=False).indices
        support = torch.zeros_like(score_flat)
        support.scatter_(1, idx, 1.0)
        score_flat = score_flat * support

    return score_flat.reshape_as(score)


def _bregman_spectral_weights(y: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
    score = _bregman_score(y, cfg)
    score = _clip_and_keep_top_scores(score, cfg)
    weights = (score > 0.0).to(dtype=y.dtype)
    return _normalize_spectral_weights(weights, float(cfg.eps))


def _weighted_maxcorr_weights(y: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
    eps = float(cfg.eps)
    y_pos = y.clamp_min(0.0)
    y_flat = y_pos.reshape(y_pos.shape[0], -1)
    y_norm = y_flat / y_flat.mean(dim=1, keepdim=True).clamp_min(eps)
    tail = str(cfg.init_bregman_tail).lower()
    if tail in {"upper", "high", "bright"}:
        score = torch.where(y_norm >= 1.0, y_norm, torch.zeros_like(y_norm))
    elif tail in {"lower", "low", "weak"}:
        score = torch.where(y_norm <= 1.0, y_norm, torch.zeros_like(y_norm))
    elif tail in {"two_sided", "two-sided", "both", "all"}:
        score = y_norm
    else:
        raise ValueError(
            "Unknown init_bregman_tail "
            f"'{cfg.init_bregman_tail}'. Expected one of "
            "{'upper', 'lower', 'two_sided'}."
        )
    clip_q = min(max(float(cfg.init_bregman_clip_quantile), 0.0), 1.0)
    if clip_q < 1.0:
        cap = torch.quantile(score, q=clip_q, dim=1, keepdim=True)
        score = torch.minimum(score, cap)
    keep_frac = min(max(float(cfg.init_bregman_keep_frac), 0.0), 1.0)
    if keep_frac < 1.0:
        keep = max(1, min(score.shape[1], int(math.ceil(keep_frac * score.shape[1]))))
        idx = torch.topk(score, k=keep, dim=1, largest=True, sorted=False).indices
        support = torch.zeros_like(score)
        support.scatter_(1, idx, 1.0)
        score = score * support
    return _normalize_spectral_weights(score.reshape_as(y), eps)


@INITIALIZER_REGISTRY.register("bregman_spectral")
class BregmanSpectralInitializer(Initializer):
    name = "bregman_spectral"

    def build(self, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        bsz, _, n, _ = y.shape
        eps = float(cfg.eps)
        weights = _bregman_spectral_weights(y, cfg)
        kernel = _gaussian_kernel2d(
            int(cfg.init_truncated_kernel_size),
            float(cfg.init_truncated_sigma),
            operator.dtype,
            y.device,
        )

        x = _complex_randn(
            (bsz, n * n),
            generator=_make_generator(int(cfg.seed), y.device),
            dtype=operator.dtype,
            cdtype=operator.cdtype,
            device=y.device,
        )
        x = _normalize_batch_vectors(x, eps)

        for _ in range(max(1, int(cfg.init_power_iters))):
            x = operator.field_adjoint(weights.to(operator.cdtype) * operator.field(x))
            x = _apply_gaussian_filter_complex(x.reshape(bsz, 1, n, n), kernel).reshape(bsz, -1)
            x = _normalize_batch_vectors(x, eps)

        normest = torch.sqrt(y.reshape(bsz, -1).clamp_min(0.0).mean(dim=1, keepdim=True).clamp_min(eps))
        x = x * normest.to(operator.cdtype)
        if cfg.init_project:
            x = _project_unit_modulus(x, eps)
        return x


@INITIALIZER_REGISTRY.register("weighted_maxcorr_spectral")
class WeightedMaxcorrSpectralInitializer(Initializer):
    name = "weighted_maxcorr_spectral"

    def build(self, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        bsz, _, n, _ = y.shape
        eps = float(cfg.eps)
        weights = _weighted_maxcorr_weights(y, cfg)
        x = _complex_randn(
            (bsz, n * n),
            generator=_make_generator(int(cfg.seed), y.device),
            dtype=operator.dtype,
            cdtype=operator.cdtype,
            device=y.device,
        )
        x = _normalize_batch_vectors(x, eps)
        for _ in range(max(1, int(cfg.init_power_iters))):
            x = operator.field_adjoint(weights.to(operator.cdtype) * operator.field(x))
            x = _normalize_batch_vectors(x, eps)
        normest = torch.sqrt(y.reshape(bsz, -1).sum(dim=1, keepdim=True).clamp_min(eps)).to(operator.cdtype)
        x = x * normest
        if cfg.init_project:
            x = _project_unit_modulus(x, eps)
        return x
