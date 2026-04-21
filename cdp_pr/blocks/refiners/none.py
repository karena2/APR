from __future__ import annotations

from cdp_pr.blocks.refiners.base import REFINER_REGISTRY, Refiner
from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator
from cdp_pr.core.state import SolverState


@REFINER_REGISTRY.register("none")
class IdentityRefiner(Refiner):
    name = "none"

    def run(self, state: SolverState, y, operator: CDPOperator, prior, cfg: CDPConfig):
        del y, operator, prior, cfg
        return state.x
