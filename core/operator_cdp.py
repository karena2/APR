from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from utils.common import add_awgn_from_snr, fft2c, ifft2c


@dataclass
class CDPObservation:
    x: torch.Tensor
    y: torch.Tensor
    field: torch.Tensor
    amplitude: torch.Tensor
    sqrt_y: torch.Tensor
    residual_intensity: torch.Tensor
    residual_amplitude: torch.Tensor
    direction: torch.Tensor


class CDPOperator:
    """Central CDP operator A_l = F D_l with explicit field and intensity APIs."""

    def __init__(
        self,
        masks: torch.Tensor,
        dtype: torch.dtype,
        cdtype: torch.dtype,
        device: torch.device,
        normalize: bool = True,
    ):
        self.masks = masks.to(device=device, dtype=dtype)
        self.dtype = dtype
        self.cdtype = cdtype
        self.device = device
        self.num_masks, self.n, _ = self.masks.shape
        self.scale = 1.0 / math.sqrt(self.num_masks) if normalize else 1.0
        self.phase = torch.exp(1j * self.masks.to(cdtype)).unsqueeze(0)
        self.phase_conj = self.phase.conj()

    def reshape_signal(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], 1, self.n, self.n).to(device=self.device, dtype=self.cdtype)

    def field(self, x: torch.Tensor) -> torch.Tensor:
        x_img = self.reshape_signal(x)
        return self.scale * fft2c(x_img * self.phase)

    def field_adjoint(self, field: torch.Tensor) -> torch.Tensor:
        tmp = ifft2c(field.to(self.cdtype))
        return (self.scale * (self.phase_conj * tmp).sum(dim=1)).reshape(field.shape[0], -1)

    def intensity(self, x: torch.Tensor) -> torch.Tensor:
        return self.field(x).abs().square().to(self.dtype)

    def intensity_vjp(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return 2.0 * self.field_adjoint(self.field(x) * v.to(self.cdtype))

    def measure(
        self,
        x: torch.Tensor,
        snr_db: float | None = None,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        return add_awgn_from_snr(self.intensity(x), snr_db, rng=rng)

    def observe(self, x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> CDPObservation:
        field = self.field(x)
        amplitude = field.abs()
        sqrt_y = torch.sqrt(y.clamp_min(0.0) + eps)
        return CDPObservation(
            x=x,
            y=y,
            field=field,
            amplitude=amplitude,
            sqrt_y=sqrt_y,
            residual_intensity=amplitude.square() - y,
            residual_amplitude=amplitude - sqrt_y,
            direction=field / (amplitude + eps),
        )
