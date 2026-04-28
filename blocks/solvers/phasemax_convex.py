from __future__ import annotations

import torch

from blocks.solvers.base import SOLVER_REGISTRY, Solver
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("phasemax_convex")
class PhaseMaxConvexSolver(Solver):
    name = "phasemax_convex"

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del likelihood, prior, cfg
        anchor = x0 / x0.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return SolverState(x=x0, x0=x0, y=y, metadata={"phasemax_anchor": anchor})

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        anchor = state.metadata.get("phasemax_anchor", state.x)
        step = max(float(cfg.step_size), float(cfg.phasemax_step), float(cfg.eps))
        candidate = state.x + step * anchor
        field = operator.field(candidate)
        projected_field = likelihood.prox_field(field, state.y, 1.0, cfg)
        state.x = operator.field_adjoint(projected_field)
        state.iteration += 1
        return state
