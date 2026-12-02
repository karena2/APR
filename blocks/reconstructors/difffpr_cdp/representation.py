from __future__ import annotations

import math

import torch


def phase_object_to_model_image(
    x: torch.Tensor,
    image_size: int,
) -> torch.Tensor:
    """Map a unit-modulus phase object to replicated RGB in [-1, 1]."""

    if not torch.is_complex(x):
        raise TypeError("CDP phase objects must be complex tensors.")
    expected = int(image_size) * int(image_size)
    if x.numel() % expected != 0:
        raise ValueError(
            f"Cannot reshape {x.numel()} values into {image_size}x{image_size} images."
        )
    phase = torch.angle(x.reshape(-1, 1, image_size, image_size))
    gray = ((phase + math.pi) / (2.0 * math.pi)).clamp(0.0, 1.0)
    return (2.0 * gray - 1.0).repeat(1, 3, 1, 1).to(torch.float32)


def model_image_to_phase_object(
    image: torch.Tensor,
    cdtype: torch.dtype,
) -> torch.Tensor:
    """Map a DiffFPR RGB clean prediction to a unit-modulus CDP object.

    The benchmark objects are grayscale phase maps, so the three FFHQ model
    channels are reduced symmetrically by their arithmetic mean.
    """

    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError(
            "DiffFPR model images must have shape [batch, 3, height, width]."
        )
    gray = ((image.to(torch.float32).clamp(-1.0, 1.0).mean(dim=1) + 1.0) / 2.0)
    phase = (2.0 * math.pi * gray) - math.pi
    return torch.exp(1j * phase).to(dtype=cdtype).reshape(image.shape[0], -1)
