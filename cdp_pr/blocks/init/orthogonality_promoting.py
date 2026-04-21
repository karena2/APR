from __future__ import annotations

import torch

from cdp_pr.blocks.init.base import INITIALIZER_REGISTRY, Initializer
from cdp_pr.blocks.init.spectral import _make_generator, _normalize_batch_vectors, _project_unit_modulus
from cdp_pr.blocks.init.null import _estimate_signal_norm, _projected_weak_energy_descent, _weak_measurement_support
from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator


@INITIALIZER_REGISTRY.register("orthogonality_promoting")
class OrthogonalityPromotingInitializer(Initializer):
    name = "orthogonality_promoting"

    def build(self, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        bsz, _, n, _ = y.shape
        eps = float(cfg.eps)
        weak_support = _weak_measurement_support(y, float(cfg.init_orthogonal_frac))

        x = torch.randn(
            (bsz, n * n),
            generator=_make_generator(int(cfg.seed), y.device),
            dtype=operator.dtype,
            device=y.device,
        ).to(operator.cdtype)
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
        return x
