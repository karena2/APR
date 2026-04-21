from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch

from utils import add_awgn_from_snr, fft2c, ifft2c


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
        self.linear_physics = None
        self.phase_retrieval = None
        self._try_bind_deepinv()

    def _try_bind_deepinv(self) -> None:
        try:
            import deepinv as dinv

            def _forward(x: torch.Tensor, **kwargs) -> torch.Tensor:
                del kwargs
                return self.scale * fft2c(x.to(self.cdtype) * self.phase)

            def _adjoint(y: torch.Tensor, **kwargs) -> torch.Tensor:
                del kwargs
                tmp = ifft2c(y.to(self.cdtype))
                return self.scale * (self.phase_conj * tmp).sum(dim=1, keepdim=True)

            self.linear_physics = dinv.physics.LinearPhysics(
                A=_forward,
                A_adjoint=_adjoint,
                img_size=(1, self.n, self.n),
            )
            self.phase_retrieval = dinv.physics.PhaseRetrieval(self.linear_physics)
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"DeepInverse unavailable ({exc}); using manual CDP ops.", RuntimeWarning)

    def reshape_signal(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], 1, self.n, self.n).to(device=self.device, dtype=self.cdtype)

    def field(self, x: torch.Tensor) -> torch.Tensor:
        x_img = self.reshape_signal(x)
        if self.linear_physics is not None:
            return self.linear_physics.A(x_img)
        return self.scale * fft2c(x_img * self.phase)

    def field_adjoint(self, field: torch.Tensor) -> torch.Tensor:
        if self.linear_physics is not None:
            return self.linear_physics.A_adjoint(field.to(self.cdtype)).reshape(field.shape[0], -1)
        tmp = ifft2c(field.to(self.cdtype))
        return (self.scale * (self.phase_conj * tmp).sum(dim=1)).reshape(field.shape[0], -1)

    def intensity(self, x: torch.Tensor) -> torch.Tensor:
        if self.phase_retrieval is not None:
            return self.phase_retrieval.A(self.reshape_signal(x)).to(self.dtype)
        return self.field(x).abs().square().to(self.dtype)

    def intensity_vjp(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        x_img = self.reshape_signal(x)
        if self.phase_retrieval is not None:
            return self.phase_retrieval.A_vjp(x_img, v.to(device=self.device, dtype=self.dtype)).reshape(x.shape[0], -1)
        return 2.0 * self.field_adjoint(self.field(x) * v.to(self.cdtype))

    def measure(self, x: torch.Tensor, snr_db: float | None = None) -> torch.Tensor:
        return add_awgn_from_snr(self.intensity(x), snr_db)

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
