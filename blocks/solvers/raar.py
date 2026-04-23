from __future__ import annotations

from blocks.init.truncated_spectral import _project_unit_modulus
from blocks.solvers.base import SOLVER_REGISTRY, Solver
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("raar")
class RAARSolver(Solver):
    name = "raar"

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del operator, likelihood, prior, cfg
        return SolverState(x=x0, x0=x0, y=y)

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        del likelihood
        beta = float(cfg.raar_beta)
        obs = operator.observe(state.x, state.y, cfg.eps)
        proj_measurement = operator.field_adjoint(obs.sqrt_y.to(operator.cdtype) * obs.direction)
        proj_object = _project_unit_modulus(state.x, float(cfg.eps))
        reflected_measurement = 2.0 * proj_measurement - state.x
        reflected_object = 2.0 * _project_unit_modulus(reflected_measurement, float(cfg.eps)) - reflected_measurement
        state.x = beta * 0.5 * (reflected_object + state.x) + (1.0 - beta) * proj_measurement
        state.iteration += 1
        return state
