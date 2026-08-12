from __future__ import annotations

import torch

from .config import DiffFPRCDPConfig
from .model import ModelBundle, load_official_bundle
from .operator import CDPOperator
from .sampler import DiffFPRCDPSampler, ProgressCallback


class DiffFPRCDPReconstructor:
    def __init__(self) -> None:
        self.bundle: ModelBundle | None = None
        self.sampler: DiffFPRCDPSampler | None = None
        self._prepared_signature: tuple[str, str] | None = None

    def prepare(self, cfg: DiffFPRCDPConfig) -> None:
        cfg.validate()
        device = torch.device(cfg.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        self.bundle = load_official_bundle(cfg.checkpoint_path, device)
        self.sampler = DiffFPRCDPSampler(self.bundle.model, self.bundle.diffusion)
        self._prepared_signature = (
            str(cfg.checkpoint_path.expanduser().resolve()),
            str(device),
        )

    def reconstruct(
        self,
        y: torch.Tensor,
        operator: CDPOperator,
        cfg: DiffFPRCDPConfig,
        seed: int,
        callback: ProgressCallback | None = None,
    ) -> torch.Tensor:
        cfg.validate()
        requested_device = torch.device(cfg.device)
        if operator.device != requested_device or y.device != requested_device:
            raise ValueError(
                "Measurement, CDP operator, and configuration must use the same device."
            )
        if operator.height != cfg.image_size or operator.width != cfg.image_size:
            raise ValueError("The CDP operator grid does not match config.image_size.")
        requested_signature = (
            str(cfg.checkpoint_path.expanduser().resolve()),
            str(requested_device),
        )
        if self.sampler is None or self._prepared_signature != requested_signature:
            self.prepare(cfg)
        if self.sampler is None:
            raise RuntimeError("Model preparation failed.")
        generator = (
            torch.Generator(device=operator.device)
            if operator.device.type == "cuda"
            else torch.Generator()
        )
        generator.manual_seed(seed)
        return self.sampler.sample(y, operator, cfg, generator, callback)
