from __future__ import annotations

from blocks.solvers.base import SOLVER_REGISTRY, Solver
from blocks.solvers.common import project_unit_modulus
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("phasemax")
class PhaseMaxSolver(Solver):
    name = "phasemax"

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del operator, likelihood, prior, cfg
        anchor = x0 / x0.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return SolverState(x=x0, x0=x0, y=y, metadata={"phasemax_anchor": anchor})

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        del likelihood
        anchor = state.metadata.get("phasemax_anchor", state.x)
        candidate = state.x + float(cfg.phasemax_step) * anchor
        field = operator.field(candidate)
        amp = field.abs()
        radius = state.y.clamp_min(0.0).sqrt()
        projected_field = field * (radius / amp.clamp_min(float(cfg.eps))).clamp_max(1.0).to(operator.cdtype)
        state.x = project_unit_modulus(operator.field_adjoint(projected_field), float(cfg.eps))
        state.iteration += 1
        return state
