from __future__ import annotations

from blocks.solvers.base import SOLVER_REGISTRY, Solver
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("wirtinger_flow")
class WirtingerFlowSolver(Solver):
    name = "wirtinger_flow"
    supports_prior_hook = True

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del operator, likelihood, prior, cfg
        return SolverState(x=x0, x0=x0, y=y)

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        del likelihood
        obs = operator.observe(state.x, state.y, cfg.eps)
        num_meas = max(1, obs.residual_intensity[0].numel())
        grad = operator.intensity_vjp(state.x, obs.residual_intensity) / float(num_meas)
        state.x = state.x - float(cfg.step_size) * grad
        state.iteration += 1
        return state

    def apply_prior(self, state: SolverState, prior, cfg: CDPConfig) -> SolverState:
        if prior.name != "none":
            state.x = prior.apply(state.x, cfg)
        return state
