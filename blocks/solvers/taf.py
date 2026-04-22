from __future__ import annotations

from blocks.solvers.base import SOLVER_REGISTRY, Solver
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("taf")
class TruncatedAmplitudeFlowSolver(Solver):
    name = "taf"
    supports_prior_hook = True

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del operator, likelihood, prior, cfg
        return SolverState(x=x0, x0=x0, y=y)

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        del likelihood
        obs = operator.observe(state.x, state.y, cfg.eps)
        gamma = max(float(cfg.taf_gamma), float(cfg.eps))
        support = (obs.amplitude >= (obs.sqrt_y / (1.0 + gamma))).to(operator.cdtype)
        truncated_residual = support * obs.residual_amplitude.to(operator.cdtype) * obs.direction
        num_meas = max(1, obs.residual_amplitude[0].numel())
        grad = operator.field_adjoint(truncated_residual) / float(num_meas)
        state.x = state.x - float(cfg.step_size) * grad
        state.iteration += 1
        state.metadata["taf_kept_fraction"] = float(support.real.mean().item())
        return state

    def apply_prior(self, state: SolverState, prior, cfg: CDPConfig) -> SolverState:
        if prior.name != "none":
            state.x = prior.apply(state.x, cfg)
        return state
