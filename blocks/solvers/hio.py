from __future__ import annotations

import torch

from blocks.init.truncated_spectral import _project_unit_modulus
from blocks.solvers.base import SOLVER_REGISTRY, Solver
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("hio")
class HIOSolver(Solver):
    name = "hio"

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del operator, likelihood, prior, cfg
        return SolverState(x=x0, x0=x0, y=y)

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        del likelihood
        beta = float(cfg.hio_beta)
        obs = operator.observe(state.x, state.y, cfg.eps)
        measurement_projection = operator.field_adjoint(obs.sqrt_y.to(operator.cdtype) * obs.direction)
        object_projection = _project_unit_modulus(measurement_projection, float(cfg.eps))
        feasible = torch.abs(measurement_projection.abs() - 1.0) <= 0.1
        state.x = torch.where(feasible, object_projection, state.x - beta * measurement_projection)
        state.iteration += 1
        return state
