from __future__ import annotations

import torch

from blocks.init.base import INITIALIZER_REGISTRY, Initializer
from blocks.init.truncated_spectral import (
    _apply_gaussian_filter_complex,
    _complex_randn,
    _gaussian_kernel2d,
    _make_generator,
    _normalize_batch_vectors,
    _project_unit_modulus,
)
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator


def _top_measurement_support(y: torch.Tensor, p: float) -> torch.Tensor:
    bsz = y.shape[0]
    y_flat = y.reshape(bsz, -1)
    keep = max(1, min(y_flat.shape[1], int(torch.ceil(torch.tensor(y_flat.shape[1] / max(float(p), 1.0))).item())))
    idx = torch.topk(y_flat, k=keep, dim=1, largest=True, sorted=False).indices
    support = torch.zeros_like(y_flat)
    support.scatter_(1, idx, 1.0)
    return support.reshape_as(y)


@INITIALIZER_REGISTRY.register("filtered_spectral")
class FilteredSpectralInitializer(Initializer):
    name = "filtered_spectral"

    def build(self, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        bsz, _, n, _ = y.shape
        eps = float(cfg.eps)
        weights = _top_measurement_support(y, float(cfg.init_truncated_spectral_alpha))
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

        scale = torch.sqrt(y.reshape(bsz, -1).mean(dim=1, keepdim=True).clamp_min(eps))
        x = x * scale.to(operator.cdtype)
        if cfg.init_project:
            x = _project_unit_modulus(x, eps)
        return x
