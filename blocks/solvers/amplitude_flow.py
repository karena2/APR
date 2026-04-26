from __future__ import annotations

import torch

from blocks.solvers.base import SOLVER_REGISTRY, Solver
from blocks.solvers.common import project_unit_modulus
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("amplitude_flow")
class AmplitudeFlowSolver(Solver):
    name = "amplitude_flow"

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del operator, likelihood, prior, cfg
        return SolverState(x=x0, x0=x0, y=y)

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        eps = float(cfg.eps)
        grad = likelihood.gradient(state.x, state.y, operator, cfg)
        grad_norm = torch.linalg.norm(grad, dim=1, keepdim=True).clamp_min(eps)
        direction = grad / grad_norm
        current_loss = likelihood.loss(state.x, state.y, operator, cfg)
        step = max(float(cfg.step_size), eps)
        x_next = state.x
        for _ in range(20):
            candidate = project_unit_modulus(state.x - step * direction, eps)
            candidate_loss = likelihood.loss(candidate, state.y, operator, cfg)
            if torch.isfinite(candidate_loss) and candidate_loss <= current_loss:
                x_next = candidate
                break
            step *= 0.5
        state.x = x_next
        state.iteration += 1
        state.metadata["amplitude_flow_step"] = float(step)
        return state
