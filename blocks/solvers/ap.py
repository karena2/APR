from __future__ import annotations

from blocks.init.truncated_spectral import _project_unit_modulus
from blocks.solvers.base import SOLVER_REGISTRY, Solver
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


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
        state.x = _project_unit_modulus(x_next, float(cfg.eps))
        state.iteration += 1
        return state
