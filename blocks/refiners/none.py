from __future__ import annotations

from blocks.refiners.base import REFINER_REGISTRY, Refiner
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@REFINER_REGISTRY.register("none")
class IdentityRefiner(Refiner):
    name = "none"

    def run(self, state: SolverState, y, operator: CDPOperator, prior, cfg: CDPConfig):
        del y, operator, prior, cfg
        return state.x
