from __future__ import annotations

import torch

from blocks.solvers.base import SOLVER_REGISTRY, Solver
from blocks.solvers.common import project_unit_modulus
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("on_red")
class OnlineREDSolver(Solver):
    name = "on_red"
    supports_prior_hook = False

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del cfg
        return SolverState(x=x0, x0=x0, y=y, metadata={"on_red_prior": prior})

    def _mask_batch(self, operator: CDPOperator, cfg: CDPConfig, iteration: int) -> torch.Tensor:
        num_masks = int(operator.num_masks)
        if num_masks <= 1:
            return torch.arange(num_masks, device=operator.device)
        frac = float(getattr(cfg, "online_batch_frac", 0.5))
        batch = max(1, min(num_masks, int(round(num_masks * frac))))
        generator = torch.Generator(device=operator.device)
        generator.manual_seed(int(cfg.seed) + int(iteration))
        perm = torch.randperm(num_masks, generator=generator, device=operator.device)
        return perm[:batch]

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        prior = state.metadata.get("on_red_prior")
        if prior is None:
            raise RuntimeError("OnlineREDSolver.initialize() must receive a prior object before stepping.")

        eps = float(cfg.eps)
        lam = max(float(cfg.prior_strength), 0.0)
        rho = max(float(cfg.step_size), eps)
        beta = min(max(float(cfg.raar_beta), 0.0), 1.0)

        idx = self._mask_batch(operator, cfg, state.iteration + 1)
        field_full = operator.field(state.x)
        field = field_full[:, idx]
        y = state.y[:, idx]

        projected = likelihood.prox_field(field, y, rho, cfg)
        full_projected = torch.zeros_like(field_full)
        full_projected[:, idx] = projected
        data_adj = operator.field_adjoint(full_projected)

        x_data = project_unit_modulus(data_adj, eps)
        use_denoiser = lam > 0.0
        if use_denoiser:
            x_denoised = project_unit_modulus(prior.apply(x_data, cfg), eps)
            x_next = project_unit_modulus((1.0 - lam) * x_data + lam * x_denoised, eps)
        else:
            x_next = x_data

        if beta > 0.0:
            x_next = project_unit_modulus(beta * x_next + (1.0 - beta) * state.x, eps)

        state.x = x_next
        state.iteration += 1
        state.metadata["on_red_batch_size"] = int(idx.numel())
        state.metadata["on_red_prior_used"] = bool(use_denoiser)
        return state
