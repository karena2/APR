from __future__ import annotations

import math

import torch


def fft2c(x: torch.Tensor) -> torch.Tensor:
    scale = math.sqrt(x.shape[-2] * x.shape[-1])
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), dim=(-2, -1)),
        dim=(-2, -1),
    ) / scale


def ifft2c(x: torch.Tensor) -> torch.Tensor:
    scale = math.sqrt(x.shape[-2] * x.shape[-1])
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(x, dim=(-2, -1)), dim=(-2, -1)),
        dim=(-2, -1),
    ) * scale


class CDPOperator:
    """Masked coded-diffraction operator A_l = F D_l."""

    def __init__(self, masks: torch.Tensor, cdtype: torch.dtype):
        if masks.ndim != 3:
            raise ValueError("masks must have shape [L, H, W].")
        self.masks = masks
        self.device = masks.device
        self.dtype = masks.dtype
        self.cdtype = cdtype
        self.num_masks, self.height, self.width = masks.shape
        self.scale = 1.0 / math.sqrt(self.num_masks)
        self.phase = torch.exp(1j * masks.to(cdtype)).unsqueeze(0)
        self.phase_conj = self.phase.conj()

    def reshape_signal(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], 1, self.height, self.width).to(self.cdtype)

    def field(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * fft2c(self.reshape_signal(x) * self.phase)

    def field_adjoint(self, field: torch.Tensor) -> torch.Tensor:
        value = self.scale * (self.phase_conj * ifft2c(field.to(self.cdtype))).sum(1)
        return value.reshape(field.shape[0], -1)

    def intensity(self, x: torch.Tensor) -> torch.Tensor:
        return self.field(x).abs().square().to(self.dtype)

    def measure(
        self,
        x: torch.Tensor,
        snr_db: float,
        generator: torch.Generator,
    ) -> torch.Tensor:
        signal = self.intensity(x)
        signal_power = torch.mean(signal.square())
        noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        noise = torch.randn(
            signal.shape,
            dtype=signal.dtype,
            device=signal.device,
            generator=generator,
        )
        return signal + noise * torch.sqrt(noise_power.clamp_min(1e-12))


def make_uniform_phase_operator(
    image_size: int,
    num_masks: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    cdtype: torch.dtype = torch.complex64,
) -> tuple[CDPOperator, torch.Tensor]:
    generator = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    generator.manual_seed(seed)
    masks = torch.empty(
        (num_masks, image_size, image_size), dtype=dtype, device=device
    ).uniform_(-math.pi, math.pi, generator=generator)
    return CDPOperator(masks, cdtype), masks


def observe(
    x: torch.Tensor,
    operator: CDPOperator,
    snr_db: float,
    seed: int,
) -> torch.Tensor:
    generator = (
        torch.Generator(device=x.device) if x.is_cuda else torch.Generator()
    )
    generator.manual_seed(seed)
    return operator.measure(x, snr_db, generator)
