from __future__ import annotations

import math

import torch

from blocks.init.base import INITIALIZER_REGISTRY, Initializer
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator


def _normalize_batch_vectors(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / torch.linalg.norm(x, dim=1, keepdim=True).clamp_min(eps)


def _project_unit_modulus(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / x.abs().clamp_min(eps)


def _make_generator(seed: int, device: torch.device) -> torch.Generator:
    gen = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    gen.manual_seed(seed)
    return gen


def _complex_randn(
    shape,
    generator: torch.Generator,
    dtype: torch.dtype,
    cdtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    real = torch.randn(shape, generator=generator, dtype=dtype, device=device)
    imag = torch.randn(shape, generator=generator, dtype=dtype, device=device)
    return torch.complex(real, imag).to(cdtype) / math.sqrt(2.0)


def _weak_measurement_support(y: torch.Tensor, frac: float) -> torch.Tensor:
    bsz = y.shape[0]
    y_flat = y.reshape(bsz, -1)
    keep = max(1, min(y_flat.shape[1], int(round(float(frac) * y_flat.shape[1]))))
    idx = torch.topk(y_flat, k=keep, dim=1, largest=False, sorted=False).indices
    support = torch.zeros_like(y_flat)
    support.scatter_(1, idx, 1.0)
    return support.reshape_as(y)


def _estimate_signal_norm(y: torch.Tensor, eps: float, cdtype: torch.dtype) -> torch.Tensor:
    bsz = y.shape[0]
    return torch.sqrt(y.reshape(bsz, -1).mean(dim=1, keepdim=True).clamp_min(eps)).to(cdtype)


def _projected_weak_energy_descent(
    x: torch.Tensor,
    weak_support: torch.Tensor,
    operator: CDPOperator,
    cfg: CDPConfig,
    step_size: float,
) -> torch.Tensor:
    eps = float(cfg.eps)
    weak_support = weak_support.to(operator.cdtype)
    for _ in range(max(1, int(cfg.init_power_iters))):
        weak_field = weak_support * operator.field(x)
        weak_grad = operator.field_adjoint(weak_field)
        x = x - step_size * weak_grad
        x = _normalize_batch_vectors(x, eps)
    return x


@INITIALIZER_REGISTRY.register("null_init")
class NullInitializer(Initializer):
    name = "null_init"

    def build(self, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        bsz, _, n, _ = y.shape
        eps = float(cfg.eps)
        weak_support = _weak_measurement_support(y, float(cfg.init_null_frac))

        x = _complex_randn(
            (bsz, n * n),
            generator=_make_generator(int(cfg.seed), y.device),
            dtype=operator.dtype,
            cdtype=operator.cdtype,
            device=y.device,
        )
        x = _normalize_batch_vectors(x, eps)
        x = _projected_weak_energy_descent(
            x=x,
            weak_support=weak_support,
            operator=operator,
            cfg=cfg,
            step_size=1.0,
        )

        normest = _estimate_signal_norm(y, eps, operator.cdtype)
        x = x * normest
        if cfg.init_project:
            x = _project_unit_modulus(x, eps)
        return x
