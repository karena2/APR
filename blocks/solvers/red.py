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
        lam = max(float(cfg.prior_strength), 0.0)
        rho = max(float(cfg.step_size), eps)

        field = operator.field(state.x)
        field_proj = likelihood.prox_field(field, state.y, rho, cfg)
        x_data = project_unit_modulus(operator.field_adjoint(field_proj), eps)

        use_denoiser = lam > 0.0 and (int(cfg.prior_every) <= 1 or (state.iteration + 1) % int(cfg.prior_every) == 0)
        if use_denoiser:
            x_denoised = project_unit_modulus(prior.apply(x_data, cfg), eps)
            x_next = project_unit_modulus((1.0 - lam) * x_data + lam * x_denoised, eps)
        else:
            x_next = x_data

        state.x = x_next
        state.iteration += 1
        state.metadata["red_field_residual"] = float(torch.linalg.norm((field_proj - field).reshape(field.shape[0], -1), dim=1).mean().item())
        state.metadata["red_prior_used"] = bool(use_denoiser)
        return state
