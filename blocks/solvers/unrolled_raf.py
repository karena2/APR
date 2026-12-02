from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from baselines.unrolled_common import UnrolledAmplitudeFlowNet, stable_complex_direction, stable_unit_projection
from blocks.solvers.base import SOLVER_REGISTRY, Solver
from blocks.solvers.common import project_unit_modulus
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState


@SOLVER_REGISTRY.register("unrolled_raf")
class UnrolledRAFSolver(Solver):
    name = "unrolled_raf"

    def __init__(self):
        self.model: UnrolledAmplitudeFlowNet | None = None
        self.loaded_checkpoint: str | None = None

    def _build_model(self, cfg: CDPConfig, device: torch.device) -> UnrolledAmplitudeFlowNet:
        return UnrolledAmplitudeFlowNet(
            image_size=int(cfg.image_size),
            num_layers=int(cfg.learned_action_layers),
            init_step=float(cfg.step_size),
            init_tau=0.2,
            use_prior=True,
            channels=int(cfg.learned_action_channels),
            denoiser_kind=str(cfg.learned_action_denoiser),
            drunet_pretrained=str(cfg.learned_action_drunet_pretrained),
            drunet_sigma=float(cfg.learned_action_drunet_sigma),
            drunet_domain=str(cfg.learned_action_drunet_domain),
            drunet_max_batch=int(cfg.learned_action_drunet_max_batch),
        ).to(device)

    def _ensure_model(self, cfg: CDPConfig, device: torch.device) -> UnrolledAmplitudeFlowNet:
        checkpoint = str(cfg.learned_action_checkpoint)
        if self.model is not None and self.loaded_checkpoint == checkpoint:
            return self.model

        model = self._build_model(cfg, device)
        path = Path(checkpoint).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"unrolled_raf checkpoint not found: {path}")
        payload = torch.load(path, map_location=device)
        state_dict = payload.get("model", payload)
        model.load_state_dict(state_dict)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self.model = model
        self.loaded_checkpoint = checkpoint
        print(f"[unrolled_raf] loaded learned action checkpoint: {path}", flush=True)
        return model

    def initialize(self, x0, y, operator: CDPOperator, likelihood, prior, cfg: CDPConfig) -> SolverState:
        del likelihood, prior
        self._ensure_model(cfg, x0.device)
        return SolverState(x=x0, x0=x0, y=y)

    def step(self, state: SolverState, operator: CDPOperator, likelihood, cfg: CDPConfig) -> SolverState:
        del likelihood
        model = self._ensure_model(cfg, state.x.device)
        with torch.no_grad():
            layer = int(state.iteration) % int(model.num_layers)
            eps = float(cfg.eps)
            x = stable_unit_projection(state.x, eps, detach_magnitude=model.detach_projection_grad)
            sqrt_y = torch.sqrt(state.y.clamp_min(0.0))
            y_mean = state.y.reshape(state.y.shape[0], -1).mean(dim=1, keepdim=True)
            y_mean = y_mean.reshape(state.y.shape[0], 1, 1, 1).clamp_min(eps)
            field = operator.field(x)
            amp = field.abs()
            direction = stable_complex_direction(field, eps, detach_magnitude=model.detach_projection_grad)
            tau = F.softplus(model.raw_taus[layer]).to(state.y.dtype)
            weight = (state.y / (state.y + tau * y_mean + eps)).clamp(0.05, 1.0)
            grad = operator.field_adjoint((weight * (amp - sqrt_y)).to(operator.cdtype) * direction)
            grad_norm = torch.linalg.norm(grad, dim=1, keepdim=True).clamp_min(eps)
            if getattr(cfg, "learned_action_use_agent_step", False):
                step = torch.as_tensor(float(cfg.step_size), dtype=grad.real.dtype, device=grad.device)
            else:
                step = F.softplus(model.raw_steps[layer]).to(grad.real.dtype)
            x = stable_unit_projection(x - step * grad / grad_norm, eps, detach_magnitude=model.detach_projection_grad)
            if model.denoiser is not None:
                lam = 0.25 * torch.sigmoid(model.raw_prior[layer]).to(grad.real.dtype)
                x_prior = model.denoiser(x, eps)
                x = stable_unit_projection((1.0 - lam) * x + lam * x_prior, eps, detach_magnitude=model.detach_projection_grad)
            state.x = project_unit_modulus(x, eps)
        state.iteration += 1
        state.metadata["unrolled_raf_layer"] = int(layer)
        state.metadata["unrolled_raf_checkpoint"] = str(cfg.learned_action_checkpoint)
        return state
