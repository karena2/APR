from __future__ import annotations

import math
import os

import torch

from core.operator_cdp import CDPOperator
from utils.common import fft2c, ifft2c


class NearFieldCDPOperator(CDPOperator):
    """Paper-matched coded near-field angular-spectrum operator.

    Implements A = F^{-1} T F with
    T(kx, ky) = exp(-j k0 z sqrt(1 - (kx/k0)^2 - (ky/k0)^2)).
    The phase mask is placed immediately after the phase object.
    """

    def __init__(
        self,
        masks: torch.Tensor,
        dtype: torch.dtype,
        cdtype: torch.dtype,
        device: torch.device,
        wavelength_m: float | None = None,
        pixel_pitch_m: float | None = None,
        distance_m: float | None = None,
        normalize: bool = True,
    ):
        super().__init__(masks, dtype, cdtype, device, normalize=normalize)
        wavelength_m = float(wavelength_m or os.environ.get("AGENTIC_NEAR_FIELD_WAVELENGTH_M", "6.70e-7"))
        pixel_pitch_m = float(pixel_pitch_m or os.environ.get("AGENTIC_NEAR_FIELD_PIXEL_PITCH_M", "6.5e-6"))
        distance_m = float(distance_m or os.environ.get("AGENTIC_NEAR_FIELD_DISTANCE_M", "0.16"))
        if wavelength_m <= 0 or pixel_pitch_m <= 0 or distance_m <= 0:
            raise ValueError("wavelength, pixel pitch, and propagation distance must be positive")
        self.wavelength_m = float(wavelength_m)
        self.pixel_pitch_m = float(pixel_pitch_m)
        self.distance_m = float(distance_m)
        # Equation (2) in Jerez et al.: angular spatial frequencies are
        # sampled in rad/m, and k0 = 2*pi/lambda.
        frequency_rad_m = 2.0 * math.pi * torch.fft.fftshift(
            torch.fft.fftfreq(self.n, d=self.pixel_pitch_m, device=device, dtype=dtype)
        )
        ky, kx = torch.meshgrid(frequency_rad_m, frequency_rad_m, indexing="ij")
        k0 = 2.0 * math.pi / self.wavelength_m
        propagating = 1.0 - (kx / k0).square() - (ky / k0).square()
        # The paper uses propagating angular-spectrum components. Frequencies
        # outside the propagating circle are suppressed rather than allowing
        # an invalid real square root.
        passband = propagating >= 0.0
        longitudinal = k0 * torch.sqrt(propagating.clamp_min(0.0))
        transfer = torch.exp((-1j * self.distance_m * longitudinal).to(cdtype))
        self.transfer = (transfer * passband.to(cdtype)).reshape(1, 1, self.n, self.n)
        self.transfer_conj = self.transfer.conj()
        self.propagating_fraction = float(passband.to(dtype).mean().item())

    def field(self, x: torch.Tensor) -> torch.Tensor:
        x_img = self.reshape_signal(x)
        spectrum = fft2c(x_img * self.phase)
        return self.scale * ifft2c(spectrum * self.transfer)

    def field_adjoint(self, field: torch.Tensor) -> torch.Tensor:
        propagated_back = ifft2c(fft2c(field.to(self.cdtype)) * self.transfer_conj)
        return (self.scale * (self.phase_conj * propagated_back).sum(dim=1)).reshape(field.shape[0], -1)

    def metadata(self) -> dict[str, float | str]:
        return {
            "forward_model": "paper_angular_spectrum",
            "reference": "Jerez et al., Deep Unrolled Single Snapshot Phase Retrieval",
            "transfer_function": "exp(-j*k0*z*sqrt(1-(kx/k0)^2-(ky/k0)^2))",
            "wavelength_m": self.wavelength_m,
            "pixel_pitch_m": self.pixel_pitch_m,
            "distance_m": self.distance_m,
            "propagating_fraction": self.propagating_fraction,
        }
