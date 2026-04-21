from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator
from cdp_pr.core.registry import ComponentRegistry


class Likelihood(ABC):
    name = "base"

    @abstractmethod
    def loss(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def gradient(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def prox_field(self, field: torch.Tensor, y: torch.Tensor, rho: float, cfg: CDPConfig) -> torch.Tensor:
        raise NotImplementedError


LIKELIHOOD_REGISTRY: ComponentRegistry[Likelihood] = ComponentRegistry("likelihood")
