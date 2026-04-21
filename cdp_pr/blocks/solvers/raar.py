from __future__ import annotations

from cdp_pr.blocks.solvers.base import SOLVER_REGISTRY, Solver
from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator
from cdp_pr.core.state import SolverState


@SOLVER_REGISTRY.register("raar")
class RAARSolver(Solver):
    name = "raar"

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del operator, likelihood, prior, cfg
        return SolverState(x=x0, x0=x0, y=y)

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        del likelihood
        beta = float(cfg.legacy_options.get("raar_beta", 0.5))
        obs = operator.observe(state.x, state.y, cfg.eps)
        proj_measurement = operator.field_adjoint(obs.sqrt_y.to(operator.cdtype) * obs.direction)
        reflected = 2.0 * proj_measurement - state.x
        state.x = beta * 0.5 * (reflected + state.x) + (1.0 - beta) * proj_measurement
        state.iteration += 1
        return state
