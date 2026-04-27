from __future__ import annotations

import torch

from blocks.solvers.base import SOLVER_REGISTRY, Solver
from blocks.solvers.common import project_unit_modulus
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("red")
class REDSolver(Solver):
    name = "red"
    supports_prior_hook = False

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del operator, likelihood
        metadata = {"red_prior": prior}
        return SolverState(x=x0, x0=x0, y=y, metadata=metadata)

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        prior = state.metadata.get("red_prior")
        if prior is None:
            raise RuntimeError("REDSolver.initialize() must receive a prior object before stepping.")

        eps = float(cfg.eps)
        step_size = max(float(cfg.step_size), eps)
        lam = max(float(cfg.prior_strength), 0.0)
        data_grad = likelihood.gradient(state.x, state.y, operator, cfg)

        use_denoiser = lam > 0.0 and (int(cfg.prior_every) <= 1 or (state.iteration + 1) % int(cfg.prior_every) == 0)
        if use_denoiser:
            x_denoised = project_unit_modulus(prior.apply(state.x, cfg), eps)
            red_grad = state.x - x_denoised
        else:
            red_grad = torch.zeros_like(state.x)

        x_next = state.x - step_size * (data_grad + lam * red_grad)
        state.x = project_unit_modulus(x_next, eps)
        state.iteration += 1
        state.metadata["red_data_grad_norm"] = float(torch.linalg.norm(data_grad.reshape(data_grad.shape[0], -1), dim=1).mean().item())
        state.metadata["red_prior_grad_norm"] = float(torch.linalg.norm(red_grad.reshape(red_grad.shape[0], -1), dim=1).mean().item())
        return state
