from __future__ import annotations

import torch

from blocks.init.truncated_spectral import _project_unit_modulus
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
        eps = float(cfg.eps)
        grad = likelihood.gradient(state.x, state.y, operator, cfg)
        grad_norm = torch.linalg.norm(grad, dim=1, keepdim=True).clamp_min(eps)
        x_norm = torch.linalg.norm(state.x, dim=1, keepdim=True).clamp_min(1.0)
        normalized_grad = grad / grad_norm
        step_scale = float(cfg.step_size) / x_norm
        x_next = state.x - step_scale.to(state.x.dtype) * normalized_grad
        if not torch.isfinite(x_next.real).all() or not torch.isfinite(x_next.imag).all():
            x_next = state.x.detach().clone()
        state.x = _project_unit_modulus(x_next, eps) if cfg.init_project else x_next
        state.metadata["wf_grad_norm"] = float(grad_norm.mean().item())
        state.iteration += 1
        return state

    def apply_prior(self, state: SolverState, prior, cfg: CDPConfig) -> SolverState:
        if prior.name != "none":
            state.x = prior.apply(state.x, cfg)
        return state
