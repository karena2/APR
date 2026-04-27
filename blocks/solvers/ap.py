from __future__ import annotations

from blocks.solvers.base import SOLVER_REGISTRY, Solver
from blocks.solvers.common import project_unit_modulus
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("ap")
class AlternatingProjectionsSolver(Solver):
    name = "ap"

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del operator, likelihood, prior, cfg
        return SolverState(x=x0, x0=x0, y=y)

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        rho = max(float(cfg.admm_rho), float(cfg.eps))
        field = operator.field(state.x)
        projected_field = likelihood.prox_field(field, state.y, rho, cfg)
        x_next = operator.field_adjoint(projected_field)
        state.x = project_unit_modulus(x_next, float(cfg.eps))
        state.iteration += 1
        return state
