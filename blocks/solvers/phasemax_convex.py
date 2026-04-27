from __future__ import annotations

import torch

from blocks.solvers.base import SOLVER_REGISTRY, Solver
from blocks.solvers.common import project_unit_modulus
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("phasemax_convex")
class PhaseMaxConvexSolver(Solver):
    name = "phasemax_convex"

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del operator, likelihood, prior, cfg
        anchor = x0 / x0.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return SolverState(x=x0, x0=x0, y=y, metadata={"phasemax_anchor": anchor})

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        anchor = state.metadata.get("phasemax_anchor", state.x)
        rho = max(float(cfg.admm_rho), float(cfg.eps))
        field = operator.field(state.x + float(cfg.phasemax_step) * anchor)
        projected_field = likelihood.prox_field(field, state.y, rho, cfg)
        x_next = operator.field_adjoint(projected_field)
        if float(cfg.step_size) > 0.0:
            x_next = x_next + float(cfg.step_size) * anchor
        state.x = project_unit_modulus(x_next, float(cfg.eps))
        state.iteration += 1
        return state
