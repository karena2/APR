from __future__ import annotations

import torch

from cdp_pr.blocks.solvers.base import SOLVER_REGISTRY, Solver
from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator
from cdp_pr.core.state import SolverState


@SOLVER_REGISTRY.register("admm")
class ADMMSolver(Solver):
    name = "admm"
    supports_prior_hook = True

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del prior
        field = operator.field(x0)
        field_dual = torch.zeros_like(field)
        prox_field = likelihood.prox_field(field, y, float(cfg.admm_rho), cfg)
        state = SolverState(x=x0, x0=x0, y=y, z=x0.clone(), dual=x0.new_zeros(x0.shape))
        state.metadata["field"] = prox_field
        state.metadata["field_dual"] = field_dual
        state.metadata["field_residual"] = float((field - prox_field).norm().item())
        state.metadata["prior_residual"] = 0.0
        return state

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        rho = float(cfg.admm_rho)
        field_dual = state.metadata["field_dual"]
        predicted_field = operator.field(state.x)
        prox_input = predicted_field + field_dual
        prev_field_var = state.metadata["field"]
        prev_z = state.z
        field_var = likelihood.prox_field(prox_input, state.y, rho, cfg)
        state.metadata["field"] = field_var
        field_dual = field_dual + predicted_field - field_var
        state.metadata["field_dual"] = field_dual

        field_consensus = operator.field_adjoint(field_var - field_dual)
        prior_consensus = state.z - state.dual
        state.x = 0.5 * (field_consensus + prior_consensus)
        state.metadata["field_residual"] = float((predicted_field - field_var).norm().item())
        state.metadata["prior_residual"] = float((state.x - state.z).norm().item())
        state.metadata["field_dual_residual"] = float((rho * (field_var - prev_field_var)).norm().item())
        state.metadata["prior_dual_residual"] = float((rho * (state.z - prev_z)).norm().item())
        state.iteration += 1
        return state

    def apply_prior(self, state: SolverState, prior, cfg: CDPConfig) -> SolverState:
        primal_plus_dual = state.x + state.dual
        state.z = prior.apply(primal_plus_dual, cfg) if prior.name != "none" else primal_plus_dual
        state.dual = state.dual + (state.x - state.z)
        return state
