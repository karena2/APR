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


@SOLVER_REGISTRY.register("pap")
class ParallelAlternatingProjectionsSolver(Solver):
    """Paper-aligned PAP map F(x)=A(b * A*x / |A*x|) for X=C^n."""

    name = "pap"

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del operator, likelihood, prior, cfg
        return SolverState(x=x0, x0=x0, y=y)

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        del likelihood
        field = operator.field(state.x)
        field_amp = field.abs()
        eps = float(cfg.eps)
        direction = field / field_amp.clamp_min(eps)
        direction = direction.where(field_amp > eps, field.new_ones(()))
        target_amp = state.y.clamp_min(0.0).sqrt()
        state.x = operator.field_adjoint(target_amp.to(operator.dtype) * direction)
        state.iteration += 1
        return state
