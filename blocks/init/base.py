from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.registry import ComponentRegistry


class Initializer(ABC):
    name = "base"

    @abstractmethod
    def build(self, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        raise NotImplementedError


INITIALIZER_REGISTRY: ComponentRegistry[Initializer] = ComponentRegistry("initializer")
