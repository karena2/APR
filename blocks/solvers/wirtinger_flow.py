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
        scale_y = target.mean(dim=(1, 2, 3), keepdim=True).clamp_min(eps)
        trunc = float(cfg.amplitude_flow_gamma)
        mask = (target >= (1.0 / (1.0 + trunc)) * scale_y).to(field.real.dtype)
        mask = mask * ((residual.abs() <= 2.0 * trunc * scale_y).to(field.real.dtype))
        grad = operator.intensity_vjp(state.x, mask * residual / scale_y)

        step = max(float(cfg.step_size), eps)
        step = min(step * 2.0, 0.5)
        x_next = project_unit_modulus(state.x + step * grad, eps)
        if not torch.isfinite(likelihood.loss(x_next, state.y, operator, cfg)):
            x_next = state.x

        state.x = x_next
        state.iteration += 1
        state.metadata["wirtinger_flow_step"] = float(step)
        return state
