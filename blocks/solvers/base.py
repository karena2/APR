from __future__ import annotations

from abc import ABC, abstractmethod

from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.registry import ComponentRegistry
from core.state import SolverState


class Solver(ABC):
    name = "base"
    supports_prior_hook = False

    @abstractmethod
    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        raise NotImplementedError

    @abstractmethod
    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        raise NotImplementedError

    def finalize(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        del operator, likelihood, cfg
        return state

    def apply_prior(self, state: SolverState, prior, cfg: CDPConfig) -> SolverState:
        del prior, cfg
        return state


SOLVER_REGISTRY: ComponentRegistry[Solver] = ComponentRegistry("solver")
