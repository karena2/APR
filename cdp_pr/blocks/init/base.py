from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator
from cdp_pr.core.registry import ComponentRegistry


class Initializer(ABC):
    name = "base"

    @abstractmethod
    def build(self, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        raise NotImplementedError


INITIALIZER_REGISTRY: ComponentRegistry[Initializer] = ComponentRegistry("initializer")
