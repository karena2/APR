from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


SAMPLING_MODES = ("paper_ddim", "released_code_ddpm")


@dataclass(frozen=True)
class DiffFPRCDPConfig:
    checkpoint: str
    image_size: int = 256
    diffusion_steps: int = 1000
    inner_raar_steps: int = 1
    raar_beta: float = 0.75
    sampling_mode: str = "released_code_ddpm"
    device: str = "cuda"
    eps: float = 1e-8

    def validate(self) -> None:
        if self.image_size != 256:
            raise ValueError("The frozen FFHQ checkpoint requires 256x256 inputs.")
        if not 1 <= self.diffusion_steps <= 1000:
            raise ValueError("diffusion_steps must lie in [1, 1000].")
        if self.inner_raar_steps < 1:
            raise ValueError("inner_raar_steps must be positive.")
        if not 0.0 <= self.raar_beta <= 1.0:
            raise ValueError("raar_beta must lie in [0, 1].")
        if self.sampling_mode not in SAMPLING_MODES:
            raise ValueError(f"sampling_mode must be one of {SAMPLING_MODES}.")
        if self.sampling_mode == "released_code_ddpm" and self.diffusion_steps != 1000:
            raise ValueError(
                "released_code_ddpm reproduces the consecutive 1000-step loop."
            )
        if not (self.device == "cpu" or self.device.startswith("cuda")):
            raise ValueError("device must be 'cpu', 'cuda', or an indexed CUDA device.")
        if self.eps <= 0:
            raise ValueError("eps must be positive.")

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.checkpoint).expanduser()
