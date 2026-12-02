from __future__ import annotations

import torch


def project_unit_modulus(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / x.abs().clamp_min(eps)
