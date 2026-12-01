from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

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
        # Instrumentation is deliberately local to each operator instance so
        # independent baselines cannot contaminate one another's counts.
        self._forward_calls = 0
        self._adjoint_calls = 0
        self._counting_suspensions = 0

    def reshape_signal(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], 1, self.n, self.n).to(device=self.device, dtype=self.cdtype)

    def field(self, x: torch.Tensor) -> torch.Tensor:
        if self._counting_suspensions == 0:
            self._forward_calls += 1
        x_img = self.reshape_signal(x)
        return self.scale * fft2c(x_img * self.phase)

    def field_adjoint(self, field: torch.Tensor) -> torch.Tensor:
        if self._counting_suspensions == 0:
            self._adjoint_calls += 1
        tmp = ifft2c(field.to(self.cdtype))
        return (self.scale * (self.phase_conj * tmp).sum(dim=1)).reshape(field.shape[0], -1)

    def reset_counters(self) -> None:
        """Reset A/A^H call counts without changing numerical operator state."""
        self._forward_calls = 0
        self._adjoint_calls = 0

    def snapshot_counters(self) -> dict[str, int]:
        """Return per-call counts; one batched invocation counts as one call."""
        forward_calls = int(self._forward_calls)
        adjoint_calls = int(self._adjoint_calls)
        return {
            "forward_calls": forward_calls,
            "adjoint_calls": adjoint_calls,
            "operator_evaluations": forward_calls + adjoint_calls,
        }

    @contextmanager
    def suspend_counting(self) -> Iterator[None]:
        """Exclude diagnostics, metrics, and figures from algorithmic counts."""
        self._counting_suspensions += 1
        try:
            yield
        finally:
            self._counting_suspensions -= 1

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
