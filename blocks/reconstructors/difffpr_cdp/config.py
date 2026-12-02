from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


SAMPLING_MODES = ("paper_ddim", "released_code_ddpm")


@dataclass(frozen=True)
class DiffFPRCDPConfig:
    """Configuration for the full DiffFPR-to-CDP adaptation.

    The neural-network architecture is intentionally frozen to the public
    DiffFPR FFHQ checkpoint.  Only inference/projection settings are exposed.
    """

    checkpoint: str = "pretrained_weights/ffhq_10m.pt"
    image_size: int = 256
    diffusion_steps: int = 1000
    inner_raar_steps: int = 1
    raar_beta: float = 0.75
    sampling_mode: str = "paper_ddim"
    device: str = "cuda"
    eps: float = 1e-8

    def validate(self) -> None:
        if int(self.image_size) != 256:
            raise ValueError(
                "The public DiffFPR FFHQ checkpoint is a 256x256 model; "
                f"received image_size={self.image_size}."
            )
        if not 1 <= int(self.diffusion_steps) <= 1000:
            raise ValueError("diffusion_steps must be in [1, 1000].")
        if int(self.inner_raar_steps) < 1:
            raise ValueError("inner_raar_steps must be at least 1.")
        if not 0.0 <= float(self.raar_beta) <= 1.0:
            raise ValueError("raar_beta must lie in [0, 1].")
        if self.sampling_mode not in SAMPLING_MODES:
            raise ValueError(
                f"Unknown sampling_mode={self.sampling_mode!r}; "
                f"expected one of {SAMPLING_MODES}."
            )
        if self.sampling_mode == "released_code_ddpm" and int(
            self.diffusion_steps
        ) != 1000:
            raise ValueError(
                "released_code_ddpm reproduces the released consecutive "
                "1000-timestep loop and therefore requires diffusion_steps=1000."
            )
        if float(self.eps) <= 0.0:
            raise ValueError("eps must be positive.")

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.checkpoint).expanduser()
