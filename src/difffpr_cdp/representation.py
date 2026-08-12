from __future__ import annotations

import math

import torch


def project_unit_modulus(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / x.abs().clamp_min(eps)


def phase_object_to_model_image(x: torch.Tensor, image_size: int) -> torch.Tensor:
    if not torch.is_complex(x):
        raise TypeError("Phase objects must be complex tensors.")
    phase = torch.angle(x.reshape(-1, 1, image_size, image_size))
    gray = ((phase + math.pi) / (2.0 * math.pi)).clamp(0.0, 1.0)
    return (2.0 * gray - 1.0).repeat(1, 3, 1, 1).to(torch.float32)


def model_image_to_phase_object(
    image: torch.Tensor,
    cdtype: torch.dtype,
) -> torch.Tensor:
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("Model images must have shape [batch, 3, height, width].")
    gray = (image.float().clamp(-1.0, 1.0).mean(dim=1) + 1.0) / 2.0
    phase = 2.0 * math.pi * gray - math.pi
    return torch.exp(1j * phase).to(cdtype).reshape(image.shape[0], -1)
