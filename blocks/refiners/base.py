from __future__ import annotations

from abc import ABC, abstractmethod

from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.registry import ComponentRegistry
from core.state import SolverState


class Refiner(ABC):
    name = "base"

    @abstractmethod
    def run(self, state: SolverState, y, operator: CDPOperator, prior, cfg: CDPConfig):
        raise NotImplementedError


REFINER_REGISTRY: ComponentRegistry[Refiner] = ComponentRegistry("refiner")
