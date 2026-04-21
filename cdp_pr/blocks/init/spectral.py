from __future__ import annotations

import torch

from cdp_pr.blocks.init.base import INITIALIZER_REGISTRY, Initializer
from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator


def _normalize_batch_vectors(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / (torch.linalg.norm(x, dim=1, keepdim=True) + eps)


def _project_unit_modulus(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / (x.abs() + eps)


def _make_generator(seed: int, device: torch.device) -> torch.Generator:
    gen = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    gen.manual_seed(seed)
    return gen


@INITIALIZER_REGISTRY.register("spectral")
class SpectralInitializer(Initializer):
    name = "spectral"

    def build(self, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        bsz, _, n, _ = y.shape
        eps = float(cfg.eps)
        x = torch.randn(
            (bsz, n * n),
            generator=_make_generator(int(cfg.seed), y.device),
            dtype=operator.dtype,
            device=y.device,
        ).to(operator.cdtype)
        x = _normalize_batch_vectors(x, eps)
        sqrt_y = torch.sqrt(y.clamp_min(0.0) + eps).to(operator.cdtype)

        for _ in range(max(1, int(cfg.init_power_iters))):
            field = operator.field(x)
            field = sqrt_y * (field / (field.abs() + eps))
            x = operator.field_adjoint(field)
            x = _normalize_batch_vectors(x, eps)

        normest = torch.sqrt(y.reshape(bsz, -1).mean(dim=1, keepdim=True).clamp_min(eps)).to(operator.cdtype)
        x = x * normest
        if cfg.init_project:
            x = _project_unit_modulus(x, eps)
        return x
