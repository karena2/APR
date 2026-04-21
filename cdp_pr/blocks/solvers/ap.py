from __future__ import annotations

from cdp_pr.blocks.solvers.base import SOLVER_REGISTRY, Solver
from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator
from cdp_pr.core.state import SolverState


@SOLVER_REGISTRY.register("ap")
class AlternatingProjectionSolver(Solver):
    name = "ap"

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del operator, likelihood, prior, cfg
        return SolverState(x=x0, x0=x0, y=y)

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        del likelihood
        obs = operator.observe(state.x, state.y, cfg.eps)
        field_proj = obs.sqrt_y.to(operator.cdtype) * obs.direction
        x_next = operator.field_adjoint(field_proj)
        state.x = x_next
        state.iteration += 1
        return state
