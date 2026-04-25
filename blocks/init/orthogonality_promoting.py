from __future__ import annotations

import torch

from blocks.init.base import INITIALIZER_REGISTRY, Initializer
from blocks.init.truncated_spectral import (
    _amplitude_projection_refine,
    _complex_randn,
    _make_generator,
    _normalize_batch_vectors,
    _project_unit_modulus,
)
from blocks.init.null import _estimate_signal_norm, _projected_weak_energy_descent, _weak_measurement_support
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator


@INITIALIZER_REGISTRY.register("orthogonality_promoting")
class OrthogonalityPromotingInitializer(Initializer):
    name = "orthogonality_promoting"

    def build(self, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        bsz, _, n, _ = y.shape
        eps = float(cfg.eps)
        weak_support = _weak_measurement_support(y, float(cfg.init_orthogonal_frac))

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
            step_size=2.0,
        )

        normest = _estimate_signal_norm(y, eps, operator.cdtype)
        x = x * normest
        if cfg.init_project:
            x = _project_unit_modulus(x, eps)
            x = _amplitude_projection_refine(x, y, operator, max(5, int(cfg.init_power_iters)), eps)
        return x
