from __future__ import annotations

import torch

from cdp_pr.blocks.refiners.base import REFINER_REGISTRY, Refiner
from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator
from cdp_pr.core.state import SolverState


@REFINER_REGISTRY.register("langevin")
class LangevinRefiner(Refiner):
    name = "langevin"

    def run(self, state: SolverState, y, operator: CDPOperator, prior, cfg: CDPConfig):
        x = state.x.detach().clone()
        step_size = float(cfg.refiner_step_size)
        noise_std = float(cfg.refiner_noise_std)
        num_steps = max(1, int(cfg.refiner_steps))

        for _ in range(num_steps):
            obs = operator.observe(x, y, cfg.eps)
            grad = operator.field_adjoint(obs.residual_amplitude.to(operator.cdtype) * obs.direction)
            noise = torch.randn_like(x) * noise_std if noise_std > 0.0 else 0.0
            x = x - step_size * grad + noise
            if prior.name != "none":
                x = prior.apply(x, cfg)
        return x
