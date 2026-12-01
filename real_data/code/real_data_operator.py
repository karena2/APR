"""Single-frame far-field operator with a calibrated probe and a coarse object grid.

Implements the randomized-probe-imaging forward model used for CXIDB-175,

    A x = sqrt(k) * F( P * U x ),

where x is the object on an (n x n) grid, U is band-limited (Fourier
zero-padding) upsampling to the (N x N) probe/detector grid, P is the
ptychographically calibrated probe, F is the centered unitary FFT (identical to
cdtools' far-field propagator), and k is an intensity scale calibrated on
training frames. The class exposes the same interface as core.operator_cdp.
CDPOperator, so the APR switcher, solvers, likelihoods, and initializers can
use it unchanged.
"""
from __future__ import annotations

import torch

from core.operator_cdp import CDPOperator
from utils.common import fft2c, ifft2c


class ProbeCDPOperator(CDPOperator):
    def __init__(
        self,
        probe: torch.Tensor,
        object_size: int,
        dtype: torch.dtype,
        cdtype: torch.dtype,
        device: torch.device,
    ):
        probe = torch.as_tensor(probe)
        if probe.ndim == 3:
            probe = probe[0]
        if probe.shape[-1] != probe.shape[-2] or probe.shape[-1] % object_size:
            raise ValueError("Probe must be square and an integer multiple of the object size.")
        self.dtype = dtype
        self.cdtype = cdtype
        self.device = device
        self.num_masks = 1
        self.n = int(object_size)
        self.n_det = int(probe.shape[-1])
        self.upsample = self.n_det // self.n
        self.scale = 1.0
        self.masks = torch.zeros((1, self.n, self.n), dtype=dtype, device=device)  # unused, kept for API parity
        self.probe = probe.to(device=device, dtype=cdtype).reshape(1, 1, self.n_det, self.n_det)
        self.phase = self.probe  # the "mask" of this operator is the complex probe
        self.phase_conj = self.probe.conj()
        self.background = None  # optional detector background (same units as y), see real_data_background_fidelity.py
        lo = (self.n_det - self.n) // 2
        self._crop = (slice(lo, lo + self.n), slice(lo, lo + self.n))

    def set_intensity_scale(self, k: float) -> None:
        """Absorb an intensity scale k into the probe, so that y ~ |A x|^2."""
        root = float(k) ** 0.5
        self.probe = self.probe * root
        self.phase = self.probe
        self.phase_conj = self.probe.conj()

    def upsample_object(self, x_img: torch.Tensor) -> torch.Tensor:
        spec = fft2c(x_img)
        padded = torch.zeros((*x_img.shape[:-2], self.n_det, self.n_det), dtype=self.cdtype, device=self.device)
        padded[..., self._crop[0], self._crop[1]] = spec
        return float(self.upsample) * ifft2c(padded)

    def upsample_adjoint(self, u: torch.Tensor) -> torch.Tensor:
        spec = fft2c(u)[..., self._crop[0], self._crop[1]]
        return float(self.upsample) * ifft2c(spec)

    def field(self, x: torch.Tensor) -> torch.Tensor:
        x_img = self.reshape_signal(x)
        return fft2c(self.probe * self.upsample_object(x_img))

    def field_adjoint(self, field: torch.Tensor) -> torch.Tensor:
        back = self.phase_conj * ifft2c(field.to(self.cdtype))
        return self.upsample_adjoint(back).sum(dim=1).reshape(field.shape[0], -1)
