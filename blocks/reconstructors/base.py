from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from core.operator_cdp import CDPOperator
from core.registry import ComponentRegistry


ProgressCallback = Callable[[dict[str, Any]], None]


@dataclass
class ReconstructionResult:
    """Output shared by end-to-end reconstructors.

    Unlike a solver step or a denoising prior, an end-to-end reconstructor owns
    the complete inference trajectory.  This is the correct abstraction for
    methods such as DiffFPR, which interleave a diffusion sampler with data
    consistency at every diffusion timestep.
    """

    x: torch.Tensor
    iterations: int
    metadata: dict[str, Any] = field(default_factory=dict)


class Reconstructor(ABC):
    name = "base"

    def prepare(self, cfg: Any) -> None:
        del cfg

    @abstractmethod
    def reconstruct(
        self,
        y: torch.Tensor,
        operator: CDPOperator,
        cfg: Any,
        *,
        seed: int,
        callback: ProgressCallback | None = None,
    ) -> ReconstructionResult:
        raise NotImplementedError


RECONSTRUCTOR_REGISTRY: ComponentRegistry[Reconstructor] = ComponentRegistry(
    "reconstructor"
)
