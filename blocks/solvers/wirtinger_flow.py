from __future__ import annotations

import torch

from blocks.solvers.base import SOLVER_REGISTRY, Solver
from blocks.solvers.common import project_unit_modulus
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("wirtinger_flow")
class WirtingerFlowSolver(Solver):
    name = "wirtinger_flow"

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del operator, likelihood, prior, cfg
        return SolverState(x=x0, x0=x0, y=y)

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        eps = float(cfg.eps)
        field = operator.field(state.x)
        intensity = field.abs().square()
        target = state.y.clamp_min(0.0)
        residual = intensity - target
        field_amp = field.abs().clamp_min(eps)
        direction = field / field_amp

        scale_y = target.mean(dim=(1, 2, 3), keepdim=True).clamp_min(eps)
        scale_x = intensity.mean(dim=(1, 2, 3), keepdim=True).clamp_min(eps)
        trunc = float(cfg.amplitude_flow_gamma)
        mask = (target >= (1.0 / (1.0 + trunc)) * scale_y).to(field.real.dtype)
        mask = mask * ((residual.abs() <= trunc * scale_y).to(field.real.dtype))
        mask = mask * ((intensity >= (1.0 / (1.0 + trunc)) * scale_x).to(field.real.dtype))

        grad = operator.intensity_vjp(state.x, mask * residual / scale_y)
        grad = grad / torch.linalg.norm(grad, dim=1, keepdim=True).clamp_min(eps)

        step = max(float(cfg.step_size), eps)
        step = min(step, 0.2)
        x_next = state.x
        current_loss = likelihood.loss(state.x, state.y, operator, cfg)
        for _ in range(10):
            candidate = project_unit_modulus(state.x - step * grad, eps)
            candidate_loss = likelihood.loss(candidate, state.y, operator, cfg)
            if torch.isfinite(candidate_loss) and candidate_loss <= current_loss:
                x_next = candidate
                break
            step *= 0.5

        state.x = project_unit_modulus(x_next, eps)
        state.iteration += 1
        state.metadata["wirtinger_flow_step"] = float(step)
        return state
