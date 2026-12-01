from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch

from blocks.reconstructors.base import (
    RECONSTRUCTOR_REGISTRY,
    ProgressCallback,
    ReconstructionResult,
    Reconstructor,
)
from blocks.reconstructors.difffpr_cdp.config import DiffFPRCDPConfig
from blocks.reconstructors.difffpr_cdp.model import (
    DiffFPRModelBundle,
    UPSTREAM_COMMIT,
    UPSTREAM_REPOSITORY,
    load_official_ffhq_bundle,
)
from blocks.reconstructors.difffpr_cdp.sampler import DiffFPRCDPSampler
from core.operator_cdp import CDPOperator


@RECONSTRUCTOR_REGISTRY.register("difffpr_cdp")
class DiffFPRCDPReconstructor(Reconstructor):
    """Full DiffFPR sampler adapted to masked coded diffraction patterns."""

    name = "difffpr_cdp"

    def __init__(self, bundle: DiffFPRModelBundle | None = None):
        self.bundle = bundle
        self.sampler: DiffFPRCDPSampler | None = None
        self._prepared_checkpoint: Path | None = None
        self._prepared_device: torch.device | None = None
        if bundle is not None:
            self.sampler = DiffFPRCDPSampler(bundle.model, bundle.diffusion)
            self._prepared_checkpoint = bundle.checkpoint_path.resolve()
            try:
                self._prepared_device = next(bundle.model.parameters()).device
            except StopIteration:
                self._prepared_device = None

    def prepare(self, cfg: DiffFPRCDPConfig) -> None:
        cfg.validate()
        device = torch.device(cfg.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("DiffFPR-CDP requested CUDA, but CUDA is unavailable.")
        checkpoint = cfg.checkpoint_path.resolve()
        if (
            self.sampler is not None
            and self._prepared_checkpoint == checkpoint
            and self._prepared_device == device
        ):
            return
        self.bundle = load_official_ffhq_bundle(checkpoint, device)
        self.sampler = DiffFPRCDPSampler(self.bundle.model, self.bundle.diffusion)
        self._prepared_checkpoint = checkpoint
        self._prepared_device = device

    def reconstruct(
        self,
        y: torch.Tensor,
        operator: CDPOperator,
        cfg: DiffFPRCDPConfig,
        *,
        seed: int | Sequence[int],
        callback: ProgressCallback | None = None,
    ) -> ReconstructionResult:
        cfg_device = torch.device(cfg.device)
        operator_device = torch.device(operator.device)
        if operator_device.type != cfg_device.type or (
            cfg_device.index is not None
            and operator_device.index not in (None, cfg_device.index)
        ):
            raise ValueError(
                "DiffFPR-CDP operator/model device mismatch: "
                f"operator={operator_device}, config={cfg_device}."
            )
        self.prepare(cfg)
        if self.sampler is None or self.bundle is None:
            raise RuntimeError("DiffFPR-CDP model preparation failed.")
        def seeded(value: int) -> torch.Generator:
            g = (
                torch.Generator(device=operator.device)
                if operator.device.type == "cuda"
                else torch.Generator()
            )
            g.manual_seed(int(value))
            return g

        # A sequence of seeds gives every image of a batch its own noise stream, so a
        # batched run reproduces the per-image runs (up to floating-point differences).
        generator = seeded(seed) if isinstance(seed, int) else [seeded(v) for v in seed]
        x, sampling_metadata = self.sampler.sample(
            y,
            operator,
            cfg,
            generator=generator,
            callback=callback,
        )
        return ReconstructionResult(
            x=x,
            iterations=int(sampling_metadata["diffusion_steps"]),
            metadata={
                **sampling_metadata,
                "method_label": "DiffFPR-CDP adaptation",
                "upstream_repository": UPSTREAM_REPOSITORY,
                "upstream_commit": UPSTREAM_COMMIT,
                "checkpoint_path": str(self.bundle.checkpoint_path),
                "checkpoint_sha256": self.bundle.checkpoint_sha256,
                "seed": int(seed) if isinstance(seed, int) else [int(v) for v in seed],
                "amplitude_guidance": (
                    "exact_unitary_amplitude_projection"
                    if int(operator.num_masks) == 1
                    else "tight_frame_amplitude_replacement_backprojection"
                ),
            },
        )
