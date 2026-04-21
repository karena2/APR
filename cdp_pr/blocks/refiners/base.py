from __future__ import annotations

from abc import ABC, abstractmethod

from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator
from cdp_pr.core.registry import ComponentRegistry
from cdp_pr.core.state import SolverState


class Refiner(ABC):
    name = "base"

    @abstractmethod
    def run(self, state: SolverState, y, operator: CDPOperator, prior, cfg: CDPConfig):
        raise NotImplementedError


REFINER_REGISTRY: ComponentRegistry[Refiner] = ComponentRegistry("refiner")
