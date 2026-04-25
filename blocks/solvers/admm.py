from __future__ import annotations

import torch

from blocks.solvers.base import SOLVER_REGISTRY, Solver
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("admm")
class ADMMSolver(Solver):
    name = "admm"
    supports_prior_hook = True

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del likelihood, prior
        field = operator.field(x0)
        return SolverState(x=x0, x0=x0, y=y, z=field.detach().clone(), dual=torch.zeros_like(field))

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        rho = max(float(cfg.admm_rho), float(cfg.eps))
        dual = torch.zeros_like(operator.field(state.x)) if state.dual is None else state.dual
        field_x = operator.field(state.x)
        z_prev = state.z if state.z is not None else field_x
        state.z = likelihood.prox_field(field_x + dual, state.y, rho, cfg)
        state.x = operator.field_adjoint(state.z - dual)
        field_next = operator.field(state.x)
        state.dual = dual + field_next - state.z
        primal = torch.linalg.norm((field_next - state.z).reshape(state.x.shape[0], -1), dim=1).mean()
        dual_res = rho * torch.linalg.norm((state.z - z_prev).reshape(state.x.shape[0], -1), dim=1).mean()
        state.metadata["field_residual"] = float(primal.item())
        state.metadata["field_dual_residual"] = float(dual_res.item())
        state.iteration += 1
        return state

    def apply_prior(self, state: SolverState, prior, cfg: CDPConfig) -> SolverState:
        if prior.name != "none":
            state.x = prior.apply(state.x, cfg)
        return state


@SOLVER_REGISTRY.register("pnp_admm")
class PlugAndPlayADMMSolver(ADMMSolver):
    name = "pnp_admm"
