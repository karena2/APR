from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from blocks.init.base import INITIALIZER_REGISTRY, Initializer
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator


def _normalize_batch_vectors(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / (torch.linalg.norm(x, dim=1, keepdim=True) + eps)


def _project_unit_modulus(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / (x.abs() + eps)


def _amplitude_projection_refine(
    x: torch.Tensor,
    y: torch.Tensor,
    operator: CDPOperator,
    iters: int,
    eps: float,
) -> torch.Tensor:
    sqrt_y = torch.sqrt(y.clamp_min(0.0) + eps).to(operator.cdtype)
    for _ in range(max(0, int(iters))):
        field = operator.field(x)
        projected = sqrt_y * field / (field.abs() + eps)
        x = operator.field_adjoint(projected)
        x = _project_unit_modulus(x, eps)
    return x


def _make_generator(seed: int, device: torch.device) -> torch.Generator:
    gen = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    gen.manual_seed(seed)
    return gen


def _complex_randn(shape, generator: torch.Generator, dtype: torch.dtype, cdtype: torch.dtype, device: torch.device) -> torch.Tensor:
    real = torch.randn(shape, generator=generator, dtype=dtype, device=device)
    imag = torch.randn(shape, generator=generator, dtype=dtype, device=device)
    return torch.complex(real, imag).to(cdtype) / math.sqrt(2.0)


def _gaussian_kernel2d(size: int, sigma: float, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    size = max(1, int(size))
    if size % 2 == 0:
        size += 1
    radius = size // 2
    axis = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    kernel_1d = torch.exp(-0.5 * (axis / max(float(sigma), 1e-8)) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(1e-12)
    return (kernel_1d[:, None] * kernel_1d[None, :]).view(1, 1, size, size)


def _apply_gaussian_filter_complex(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    padding = kernel.shape[-1] // 2
    real = F.conv2d(x.real, kernel.to(dtype=x.real.dtype, device=x.device), padding=padding)
    imag = F.conv2d(x.imag, kernel.to(dtype=x.real.dtype, device=x.device), padding=padding)
    return torch.complex(real, imag)


def _top_measurement_support(y: torch.Tensor, p: float) -> torch.Tensor:
    bsz = y.shape[0]
    y_flat = y.reshape(bsz, -1)
    keep = max(1, min(y_flat.shape[1], int(math.ceil(y_flat.shape[1] / max(float(p), 1.0)))))
    idx = torch.topk(y_flat, k=keep, dim=1, largest=True, sorted=False).indices
    support = torch.zeros_like(y_flat)
    support.scatter_(1, idx, 1.0)
    return support.reshape_as(y)


def _normalize_spectral_weights(
    weights: torch.Tensor,
    eps: float,
    fallback: torch.Tensor | None = None,
    allow_negative: bool = False,
) -> torch.Tensor:
    bsz = weights.shape[0]
    flat = weights.reshape(bsz, -1)
    if not allow_negative:
        flat = flat.clamp_min(0.0)
    if fallback is not None:
        fallback_flat = fallback.reshape(bsz, -1).clamp_min(0.0)
        empty = flat.abs().sum(dim=1, keepdim=True) <= eps
        flat = torch.where(empty, fallback_flat, flat)
    empty = flat.abs().sum(dim=1, keepdim=True) <= eps
    flat = torch.where(empty, torch.ones_like(flat), flat)
    scale = flat.abs().mean(dim=1, keepdim=True).clamp_min(eps)
    return (flat / scale).reshape_as(weights)


def _truncated_intensity_weights(y: torch.Tensor, alpha: float, eps: float) -> torch.Tensor:
    bsz = y.shape[0]
    y_pos = y.clamp_min(0.0)
    y_flat = y_pos.reshape(bsz, -1)
    mean_y = y_flat.mean(dim=1, keepdim=True).clamp_min(eps)
    cutoff = max(float(alpha), 1.0) * mean_y
    weights = torch.minimum(y_flat, cutoff)
    return _normalize_spectral_weights(weights.reshape_as(y), eps, fallback=y_pos)


@INITIALIZER_REGISTRY.register("truncated_spectral")
class TruncatedSpectralInitializer(Initializer):
    name = "truncated_spectral"

    def build(self, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        bsz, _, n, _ = y.shape
        eps = float(cfg.eps)
        weights = _truncated_intensity_weights(y, float(cfg.init_truncated_spectral_alpha), eps)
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

        normest = torch.sqrt(y.reshape(bsz, -1).mean(dim=1, keepdim=True).clamp_min(eps)).to(operator.cdtype)
        x = x * normest
        if cfg.init_project:
            x = _project_unit_modulus(x, eps)
            x = _amplitude_projection_refine(x, y, operator, max(5, int(cfg.init_power_iters)), eps)
        return x
