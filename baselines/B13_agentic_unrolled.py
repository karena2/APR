from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines.common import (  # noqa: E402
    amplitude_error,
    list_images,
    load_phase_object,
    load_phase_batch,
    make_operator,
    measurement_residual,
    observe_cdp,
    observe_cdp_batch,
    relative_error,
    resolve_device,
    save_sample_figure,
)
from blocks.init import bregman_spectral as _bregman_spectral  # noqa: E402,F401
from blocks.init import truncated_spectral as _truncated_spectral  # noqa: E402,F401
from blocks.init.base import INITIALIZER_REGISTRY  # noqa: E402
from config.schema import CDPConfig  # noqa: E402
from core.operator_cdp import CDPOperator  # noqa: E402
from utils.common import get_dtypes  # noqa: E402
from utils.io import write_json  # noqa: E402
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr  # noqa: E402


ACTION_NAMES = ("stop", "amplitude_flow", "raar", "admm", "learned_prox")
LEARNED_PROX_INDEX = ACTION_NAMES.index("learned_prox")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "B13 agentic-unrolled baseline: differentiable unrolled action mixer with a trainable "
            "controller, learned proximal/filter block, and no pretrained unrolling checkpoint."
        )
    )
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "all"])
    parser.add_argument("--train-split", type=str, default="train", choices=["train", "validation", "all"])
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/B13_agentic_unrolled")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default=4)
    parser.add_argument("--mask-design", type=str, default="uniform_phase", choices=["gaussian", "uniform_phase", "binary_j"])
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=10000, help="Use all train images when set to 0.")
    parser.add_argument("--train-start-index", type=int, default=0)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--train-epochs", type=int, default=50)
    parser.add_argument(
        "--extra-train-epochs",
        type=int,
        default=0,
        help="When resuming from a checkpoint, train this many additional epochs beyond the saved epoch.",
    )
    parser.add_argument("--train-lr", type=float, default=8e-4)
    parser.add_argument("--train-weight-decay", type=float, default=1e-5)
    parser.add_argument("--train-loss", type=str, default="phase_mse", choices=["phase_corr", "phase_mse", "phase_psnr"])
    parser.add_argument("--train-data-weight", type=float, default=0.02)
    parser.add_argument("--train-entropy-weight", type=float, default=0.0)
    parser.add_argument("--train-action-smooth-weight", type=float, default=1e-4)
    parser.add_argument("--prox-aux-weight", type=float, default=0.05)
    parser.add_argument("--prox-warmup-epochs", type=int, default=5)
    parser.add_argument("--prox-warmup-min-weight", type=float, default=0.15)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--val-samples", type=int, default=10)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--prox-channels", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--init", type=str, default="bregman_spectral", choices=["truncated_spectral", "bregman_spectral"])
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-project", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init-truncated-spectral-alpha", type=float, default=1.0)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=5)
    parser.add_argument("--init-truncated-sigma", type=float, default=1.25)
    parser.add_argument("--init-bregman-divergence", type=str, default="l2", choices=["kl", "poisson", "itakura_saito", "l2"])
    parser.add_argument("--init-bregman-tail", type=str, default="upper", choices=["upper", "lower", "two_sided"])
    parser.add_argument("--init-bregman-keep-frac", type=float, default=0.5)
    parser.add_argument("--init-bregman-clip-quantile", type=float, default=1.0)
    parser.add_argument("--step-size-min", type=float, default=1e-4)
    parser.add_argument("--step-size-max", type=float, default=0.10)
    parser.add_argument("--rho-min", type=float, default=0.01)
    parser.add_argument("--rho-max", type=float, default=5.0)
    parser.add_argument("--raar-beta-min", type=float, default=0.25)
    parser.add_argument("--raar-beta-max", type=float, default=0.85)
    parser.add_argument("--prox-strength-max", type=float, default=0.35)
    parser.add_argument("--prox-delta-max", type=float, default=1.0)
    parser.add_argument("--action-top-k", type=int, default=2)
    parser.add_argument("--action-temperature", type=float, default=0.5)
    parser.add_argument("--residual-relax-max", type=float, default=0.8)
    parser.add_argument("--robust-delta", type=float, default=0.02)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--save-figures", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-reconstructions", action="store_true")
    return parser


def build_config(args: argparse.Namespace, device: torch.device) -> CDPConfig:
    return CDPConfig(
        init=args.init,
        solver="agentic_unrolled",
        likelihood="agentic_mixture",
        prior="learned_proximal",
        image_size=args.image_size,
        num_masks=args.num_masks,
        mask_type=args.mask_design,
        max_iters=args.num_layers,
        step_size=args.step_size_max,
        raar_beta=0.55,
        admm_rho=1.0,
        init_power_iters=args.init_power_iters,
        init_project=args.init_project,
        init_truncated_spectral_alpha=args.init_truncated_spectral_alpha,
        init_truncated_kernel_size=args.init_truncated_kernel_size,
        init_truncated_sigma=args.init_truncated_sigma,
        init_bregman_divergence=args.init_bregman_divergence,
        init_bregman_tail=args.init_bregman_tail,
        init_bregman_keep_frac=args.init_bregman_keep_frac,
        init_bregman_clip_quantile=args.init_bregman_clip_quantile,
        robust_delta=args.robust_delta,
        eps=args.eps,
        snr_db=args.snr_db,
        seed=args.seed,
        precision=args.precision,
        device=str(device),
        dataset_name="faces256",
        split=args.split,
        batch_size=args.train_batch_size,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
    )


def stable_unit(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / x.abs().clamp_min(eps)


def complex_inner_correlation(x_hat: torch.Tensor, x_true: torch.Tensor, eps: float) -> torch.Tensor:
    prod = x_hat.reshape(x_hat.shape[0], -1) * x_true.reshape(x_true.shape[0], -1).conj()
    return prod.mean(dim=1).abs().clamp_min(eps)


def phase_correlation_loss(x_hat: torch.Tensor, x_true: torch.Tensor, eps: float) -> torch.Tensor:
    return (1.0 - complex_inner_correlation(x_hat, x_true, eps)).mean()


def phase_mse_loss(x_hat: torch.Tensor, x_true: torch.Tensor, eps: float) -> torch.Tensor:
    del eps
    x_hat_flat = x_hat.reshape(x_hat.shape[0], -1)
    x_true_flat = x_true.reshape(x_true.shape[0], -1)
    phase = torch.angle((x_hat_flat * x_true_flat.conj()).mean(dim=1)).reshape(-1, 1)
    aligned = x_hat_flat * torch.exp(-1j * phase)
    error = torch.remainder(torch.angle(aligned) - torch.angle(x_true_flat) + torch.pi, 2.0 * torch.pi) - torch.pi
    return error.square().mean()


def reconstruction_loss(x_hat: torch.Tensor, x_true: torch.Tensor, eps: float, loss_name: str) -> torch.Tensor:
    if loss_name == "phase_corr":
        return phase_correlation_loss(x_hat, x_true, eps)
    phase_mse = phase_mse_loss(x_hat, x_true, eps)
    if loss_name == "phase_psnr":
        return torch.log(phase_mse.clamp_min(eps))
    return phase_mse


def proximal_auxiliary_loss(
    prox_outputs: list[torch.Tensor],
    x_true: torch.Tensor,
    eps: float,
    loss_name: str,
) -> torch.Tensor:
    if not prox_outputs:
        return x_true.real.new_tensor(0.0)
    weights = torch.linspace(
        1.0 / len(prox_outputs),
        1.0,
        steps=len(prox_outputs),
        dtype=x_true.real.dtype,
        device=x_true.device,
    )
    losses = torch.stack([reconstruction_loss(x_prox, x_true, eps, loss_name) for x_prox in prox_outputs])
    return (losses * weights).sum() / weights.sum().clamp_min(eps)


def current_prox_warmup_min_weight(args: argparse.Namespace, epoch: int) -> float:
    warmup_epochs = max(0, int(args.prox_warmup_epochs))
    min_weight = min(max(float(args.prox_warmup_min_weight), 0.0), 1.0)
    if warmup_epochs <= 0 or min_weight <= 0.0 or int(epoch) > warmup_epochs:
        return 0.0
    return min_weight


def amplitude_data_loss(x_hat: torch.Tensor, y: torch.Tensor, operator: CDPOperator, eps: float) -> torch.Tensor:
    pred = operator.field(x_hat).abs()
    target = torch.sqrt(y.clamp_min(0.0) + eps)
    return (pred - target).square().mean()


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = max(1, min(8, out_channels))
        self.proj = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.proj(x))


class AgenticProximal(nn.Module):
    """Residual U-Net proximal that predicts a phase correction on the object manifold."""

    def __init__(self, channels: int, delta_max: float):
        super().__init__()
        channels = max(8, int(channels))
        self.delta_max = float(delta_max)
        self.enc1 = ResidualConvBlock(6, channels)
        self.down1 = nn.Sequential(nn.Conv2d(channels, 2 * channels, 3, stride=2, padding=1), nn.SiLU(inplace=True))
        self.enc2 = ResidualConvBlock(2 * channels, 2 * channels)
        self.down2 = nn.Sequential(nn.Conv2d(2 * channels, 4 * channels, 3, stride=2, padding=1), nn.SiLU(inplace=True))
        self.bottleneck = nn.Sequential(
            ResidualConvBlock(4 * channels, 4 * channels),
            ResidualConvBlock(4 * channels, 4 * channels),
        )
        self.up2 = nn.ConvTranspose2d(4 * channels, 2 * channels, 2, stride=2)
        self.dec2 = ResidualConvBlock(4 * channels, 2 * channels)
        self.up1 = nn.ConvTranspose2d(2 * channels, channels, 2, stride=2)
        self.dec1 = ResidualConvBlock(2 * channels, channels)
        self.out = nn.Conv2d(channels, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _features(
        self,
        x: torch.Tensor,
        grad: torch.Tensor,
        image_size: int,
        layer_ratio: float,
        eps: float,
    ) -> torch.Tensor:
        bsz = x.shape[0]
        phase = torch.angle(x.reshape(bsz, image_size, image_size))
        grad_img = grad.reshape(bsz, image_size, image_size)
        grad_scale = torch.sqrt(
            (grad_img.real.square() + grad_img.imag.square()).reshape(bsz, -1).mean(dim=1, keepdim=True)
        ).clamp_min(eps)
        grad_scale = grad_scale.reshape(bsz, 1, 1)
        grad_real = torch.clamp(grad_img.real / grad_scale, -5.0, 5.0)
        grad_imag = torch.clamp(grad_img.imag / grad_scale, -5.0, 5.0)
        grad_mag = torch.log1p(grad_img.abs() / grad_scale)
        layer = torch.full_like(phase, float(layer_ratio))
        return torch.stack([torch.cos(phase), torch.sin(phase), grad_real, grad_imag, grad_mag, layer], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        grad: torch.Tensor,
        image_size: int,
        strength: torch.Tensor,
        layer_ratio: float,
        eps: float,
    ) -> torch.Tensor:
        bsz = x.shape[0]
        phase = torch.angle(x.reshape(bsz, image_size, image_size))
        features = self._features(x, grad, image_size, layer_ratio, eps)
        e1 = self.enc1(features)
        e2 = self.enc2(self.down1(e1))
        bottleneck = self.bottleneck(self.down2(e2))
        d2 = self.up2(bottleneck)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        delta = self.delta_max * torch.tanh(self.out(d1)).squeeze(1).reshape(bsz, -1)
        next_phase = phase.reshape(bsz, -1) + strength.reshape(-1, 1) * delta
        return torch.exp(1j * next_phase).to(x.dtype)


class AgenticUnrolledNet(nn.Module):
    def __init__(
        self,
        image_size: int,
        num_layers: int,
        hidden_dim: int,
        prox_channels: int,
        step_range: tuple[float, float],
        rho_range: tuple[float, float],
        beta_range: tuple[float, float],
        prox_strength_max: float,
        prox_delta_max: float,
        action_top_k: int,
        action_temperature: float,
        residual_relax_max: float,
        eps: float,
    ):
        super().__init__()
        self.image_size = int(image_size)
        self.num_layers = int(num_layers)
        self.step_min, self.step_max = step_range
        self.rho_min, self.rho_max = rho_range
        self.beta_min, self.beta_max = beta_range
        self.prox_strength_max = float(prox_strength_max)
        self.action_top_k = max(1, min(int(action_top_k), len(ACTION_NAMES)))
        self.action_temperature = max(float(action_temperature), float(eps))
        self.residual_relax_max = float(residual_relax_max)
        self.eps = float(eps)
        self.controller = nn.Sequential(
            nn.Linear(7, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.action_head = nn.Linear(hidden_dim, len(ACTION_NAMES))
        self.param_head = nn.Linear(hidden_dim, 5)
        self.prox = AgenticProximal(prox_channels, prox_delta_max)
        self.last_action_entropy = torch.tensor(0.0)
        self.last_action_smoothness = torch.tensor(0.0)

    def _action_weights(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dense = torch.softmax(logits / self.action_temperature, dim=-1)
        if self.action_top_k >= len(ACTION_NAMES):
            return dense, dense
        top_values, top_indices = torch.topk(dense, k=self.action_top_k, dim=-1)
        sparse = torch.zeros_like(dense).scatter(1, top_indices, top_values)
        sparse = sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        straight_through = dense + (sparse - dense).detach()
        return straight_through, dense

    def _apply_action_floor(self, weights: torch.Tensor, action_index: int, min_weight: float) -> torch.Tensor:
        min_weight = min(max(float(min_weight), 0.0), 1.0)
        if min_weight <= 0.0:
            return weights
        current = weights[:, action_index : action_index + 1]
        needs_floor = (current < min_weight).to(weights.dtype)
        if float(needs_floor.detach().sum().item()) == 0.0:
            return weights
        floor_value = weights.new_tensor(min_weight)
        other_weights = weights.clone()
        other_weights[:, action_index] = 0.0
        other_sum = other_weights.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        floored = other_weights / other_sum * (1.0 - floor_value)
        floored[:, action_index] = floor_value
        return needs_floor * floored + (1.0 - needs_floor) * weights

    def _obs(
        self,
        x: torch.Tensor,
        x_prev: torch.Tensor,
        y: torch.Tensor,
        operator: CDPOperator,
        grad: torch.Tensor,
        layer: int,
    ) -> torch.Tensor:
        pred = operator.field(x).abs()
        target = torch.sqrt(y.clamp_min(0.0) + self.eps)
        residual = torch.linalg.norm((pred - target).reshape(y.shape[0], -1), dim=1)
        denom = torch.linalg.norm(target.reshape(y.shape[0], -1), dim=1).clamp_min(self.eps)
        meas = residual / denom
        update = torch.linalg.norm((x - x_prev).reshape(x.shape[0], -1), dim=1)
        update = update / torch.linalg.norm(x_prev.reshape(x_prev.shape[0], -1), dim=1).clamp_min(self.eps)
        grad_norm = torch.linalg.norm(grad.reshape(grad.shape[0], -1), dim=1)
        amp_mean = pred.reshape(pred.shape[0], -1).mean(dim=1)
        y_mean = target.reshape(target.shape[0], -1).mean(dim=1)
        iter_ratio = torch.full_like(meas, float(layer) / max(self.num_layers - 1, 1))
        return torch.stack(
            [
                torch.log1p(meas),
                torch.log1p(update),
                torch.log1p(grad_norm),
                torch.log1p(amp_mean),
                torch.log1p(y_mean),
                iter_ratio,
                torch.ones_like(meas),
            ],
            dim=1,
        )

    def _amplitude_grad(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator) -> torch.Tensor:
        field = operator.field(x)
        amp = field.abs()
        direction = field / amp.clamp_min(self.eps)
        target = torch.sqrt(y.clamp_min(0.0) + self.eps)
        return operator.field_adjoint((amp - target).to(operator.cdtype) * direction)

    def _robust_grad(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, robust_delta: float) -> torch.Tensor:
        field = operator.field(x)
        amp = field.abs()
        direction = field / amp.clamp_min(self.eps)
        target = torch.sqrt(y.clamp_min(0.0) + self.eps)
        residual = amp - target
        delta = max(float(robust_delta), self.eps)
        score = torch.clamp(residual, min=-delta, max=delta)
        return operator.field_adjoint(score.to(operator.cdtype) * direction)

    def _prox_field(self, field: torch.Tensor, y: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
        target = torch.sqrt(y.clamp_min(0.0) + self.eps)
        amp = field.abs()
        direction = field / amp.clamp_min(self.eps)
        rho_view = rho.reshape(-1, 1, 1, 1)
        amplitude = (target + rho_view * amp) / (1.0 + rho_view)
        return amplitude.to(field.real.dtype) * direction

    def forward(
        self,
        x0: torch.Tensor,
        y: torch.Tensor,
        operator: CDPOperator,
        robust_delta: float = 0.02,
        return_actions: bool = False,
        prox_min_weight: float = 0.0,
        return_aux: bool = False,
    ):
        x = stable_unit(x0, self.eps)
        x_prev = x
        z = operator.field(x).detach()
        dual = torch.zeros_like(z)
        action_rows = []
        aux: dict[str, list[torch.Tensor]] = {"prox_outputs": [], "prox_weights": []}
        prev_weights: torch.Tensor | None = None
        entropy_terms = []
        smooth_terms = []

        for layer in range(self.num_layers):
            grad_amp = self._amplitude_grad(x, y, operator)
            grad_rob = self._robust_grad(x, y, operator, robust_delta)
            grad = 0.5 * (grad_amp + grad_rob)
            obs = self._obs(x, x_prev, y, operator, grad, layer)
            feat = self.controller(torch.nan_to_num(obs, nan=0.0, posinf=1e3, neginf=-1e3))
            weights, dense_weights = self._action_weights(self.action_head(feat))
            weights = self._apply_action_floor(weights, LEARNED_PROX_INDEX, prox_min_weight)
            entropy_terms.append(-(dense_weights * torch.log(dense_weights.clamp_min(self.eps))).sum(dim=-1).mean())
            if prev_weights is not None:
                smooth_terms.append((weights - prev_weights).square().mean())
            params = torch.sigmoid(self.param_head(feat))
            step = self.step_min * (self.step_max / self.step_min) ** params[:, 0]
            rho = self.rho_min * (self.rho_max / self.rho_min) ** params[:, 1]
            beta = self.beta_min + (self.beta_max - self.beta_min) * params[:, 2]
            prox_strength = self.prox_strength_max * params[:, 3]
            residual_relax = self.residual_relax_max * params[:, 4]

            grad_norm = torch.linalg.norm(grad.reshape(grad.shape[0], -1), dim=1, keepdim=True).clamp_min(self.eps)
            x_af = stable_unit(x - step.reshape(-1, 1) * grad / grad_norm, self.eps)

            field = operator.field(x)
            proj_meas = operator.field_adjoint(self._prox_field(field, y, rho))
            reflected_meas = 2.0 * proj_meas - x
            reflected_obj = 2.0 * stable_unit(reflected_meas, self.eps) - reflected_meas
            x_raar = stable_unit(beta.reshape(-1, 1) * 0.5 * (reflected_obj + x) + (1.0 - beta).reshape(-1, 1) * proj_meas, self.eps)

            shifted = field + dual
            z_next = self._prox_field(shifted, y, rho)
            x_admm = stable_unit(operator.field_adjoint(z_next - dual), self.eps)
            dual_next = dual + operator.field(x_admm) - z_next

            layer_ratio = float(layer) / max(self.num_layers - 1, 1)
            x_prox = self.prox(x, grad, self.image_size, prox_strength, layer_ratio, self.eps)
            if return_aux:
                aux["prox_outputs"].append(x_prox)
                aux["prox_weights"].append(weights[:, LEARNED_PROX_INDEX].mean())
            candidates = torch.stack([x, x_af, x_raar, x_admm, x_prox], dim=-1)
            phase_delta = torch.angle(candidates * x.unsqueeze(-1).conj())
            mixed_delta = (phase_delta * weights.unsqueeze(1)).sum(dim=-1)
            current_phase = torch.angle(x)
            x_next = torch.exp(1j * (current_phase + residual_relax.reshape(-1, 1) * mixed_delta)).to(x.dtype)

            if return_actions:
                top = weights.argmax(dim=-1)
                for batch_index in range(x.shape[0]):
                    row = {
                        "layer": int(layer),
                        "batch_index": int(batch_index),
                        "top_action": ACTION_NAMES[int(top[batch_index].item())],
                        "step_size": float(step[batch_index].detach().item()),
                        "admm_rho": float(rho[batch_index].detach().item()),
                        "raar_beta": float(beta[batch_index].detach().item()),
                        "prox_strength": float(prox_strength[batch_index].detach().item()),
                        "residual_relax": float(residual_relax[batch_index].detach().item()),
                        "action_temperature": float(self.action_temperature),
                        "action_top_k": int(self.action_top_k),
                    }
                    for action_index, action_name in enumerate(ACTION_NAMES):
                        row[f"weight_{action_name}"] = float(weights[batch_index, action_index].detach().item())
                    action_rows.append(row)

            x_prev = x
            x = x_next
            z = z_next
            dual = dual_next
            prev_weights = weights

        self.last_action_entropy = torch.stack(entropy_terms).mean() if entropy_terms else x.real.new_tensor(0.0)
        self.last_action_smoothness = torch.stack(smooth_terms).mean() if smooth_terms else x.real.new_tensor(0.0)

        if return_actions and return_aux:
            return x, action_rows, aux
        if return_actions:
            return x, action_rows
        if return_aux:
            return x, aux
        return x


def load_batch(paths: list[Path], image_size: int, cdtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    xs = []
    grays = []
    for path in paths:
        x, gray = load_phase_object(path, image_size, cdtype, device)
        xs.append(x)
        grays.append(gray)
    return torch.cat(xs, dim=0), torch.cat(grays, dim=0)


def select_train_paths(args: argparse.Namespace) -> list[Path]:
    train_paths = list_images(Path(args.data_dir).expanduser(), args.train_split)
    train_paths = train_paths[max(0, int(args.train_start_index)) :]
    max_train = int(args.max_train_samples)
    return train_paths[:max_train] if max_train > 0 else train_paths


def maybe_load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoint: Path,
    device: torch.device,
) -> tuple[bool, list[dict[str, object]], bool]:
    if not checkpoint.exists():
        return False, [], False
    payload = torch.load(checkpoint, map_location=device)
    state_dict = payload.get("model_state_dict", payload.get("model", payload))
    partial = False
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        current_state = model.state_dict()
        compatible_state = {}
        skipped_keys = []
        for key, value in state_dict.items():
            if key in current_state and tuple(value.shape) == tuple(current_state[key].shape):
                compatible_state[key] = value
            else:
                skipped_keys.append(key)
        if not compatible_state:
            raise
        load_result = model.load_state_dict(compatible_state, strict=False)
        partial = True
        print(
            "[B13] partially loaded checkpoint after architecture change: "
            f"loaded_tensors={len(compatible_state)} skipped_tensors={len(skipped_keys)} "
            f"missing_tensors={len(load_result.missing_keys)}. Training history is reset.",
            flush=True,
        )
    if not partial and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    metadata = payload.get("metadata", {})
    history = metadata.get("history", []) if isinstance(metadata, dict) and not partial else []
    return True, history, partial


def last_completed_epoch(history: list[dict[str, object]]) -> int:
    if not history:
        return 0
    try:
        return int(float(history[-1].get("epoch", 0)))
    except (TypeError, ValueError):
        return 0


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoint: Path,
    metadata: dict[str, object],
) -> None:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": metadata,
        },
        checkpoint,
    )


def save_epoch_checkpoint(
    args: argparse.Namespace,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoint_path: Path,
    cfg: CDPConfig,
    history: list[dict[str, object]],
    total_requested_epochs: int,
) -> None:
    epoch = last_completed_epoch(history)
    metadata = {
        "history": history,
        "config": asdict(cfg),
        "last_completed_epoch": epoch,
        "total_requested_epochs": int(total_requested_epochs),
    }
    latest_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_latest{checkpoint_path.suffix}")
    epoch_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_epoch_{epoch:03d}{checkpoint_path.suffix}")
    save_checkpoint(model, optimizer, latest_path, metadata)
    save_checkpoint(model, optimizer, epoch_path, metadata)
    write_json(
        {
            "checkpoint_latest": latest_path.as_posix(),
            "checkpoint_epoch": epoch_path.as_posix(),
            "last_completed_epoch": epoch,
            "total_requested_epochs": int(total_requested_epochs),
            "history": history,
        },
        checkpoint_path.parent / "training_history.json",
    )
    print(
        f"[B13 train] saved epoch checkpoint: {latest_path.as_posix()} "
        f"(last_completed_epoch={epoch})",
        flush=True,
    )


def evaluate_subset(
    args: argparse.Namespace,
    model: AgenticUnrolledNet,
    operator: CDPOperator,
    cfg: CDPConfig,
    cdtype: torch.dtype,
    device: torch.device,
    max_samples: int,
) -> dict[str, float]:
    paths = list_images(Path(args.data_dir).expanduser(), args.split)
    selected = paths[args.start_index : args.start_index + max(0, int(max_samples))]
    if not selected:
        return {"val_phase_psnr_db": 0.0}
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    was_training = model.training
    model.eval()
    psnrs = []
    batch_size = max(1, int(args.eval_batch_size))
    with torch.no_grad():
        for offset in range(0, len(selected), batch_size):
            batch_paths = selected[offset : offset + batch_size]
            sample_start = int(args.start_index) + offset
            x_true, _ = load_phase_batch(batch_paths, args.image_size, cdtype, device)
            y = observe_cdp_batch(x_true, operator, args.snr_db, int(args.seed) + sample_start)
            x0 = initializer.build(y, operator, cfg)
            x_hat = model(x0, y, operator, robust_delta=args.robust_delta)
            for batch_index in range(x_true.shape[0]):
                psnrs.append(float(compute_global_phase_psnr(x_hat[batch_index : batch_index + 1], x_true[batch_index : batch_index + 1])))
    if was_training:
        model.train()
    return {"val_phase_psnr_db": float(mean(psnrs)) if psnrs else 0.0}


def train_model(
    args: argparse.Namespace,
    model: AgenticUnrolledNet,
    optimizer: torch.optim.Optimizer,
    operator: CDPOperator,
    cfg: CDPConfig,
    dtype: torch.dtype,
    cdtype: torch.dtype,
    device: torch.device,
    checkpoint_path: Path,
    initial_history: list[dict[str, object]] | None = None,
    start_epoch: int = 1,
    end_epoch: int | None = None,
) -> list[dict[str, object]]:
    del dtype
    train_paths = select_train_paths(args)
    if not train_paths:
        raise ValueError("No training samples selected.")
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    history: list[dict[str, object]] = list(initial_history or [])
    batch_size = max(1, int(args.train_batch_size))
    total_epochs = int(end_epoch if end_epoch is not None else args.train_epochs)
    model.train()
    print(f"[B13 train] using {len(train_paths)} images from split={args.train_split}", flush=True)

    for epoch in range(int(start_epoch), total_epochs + 1):
        generator = torch.Generator()
        generator.manual_seed(int(args.seed) + epoch)
        order = torch.randperm(len(train_paths), generator=generator).tolist()
        losses = []
        psnrs = []
        recon_losses = []
        data_losses = []
        entropy_losses = []
        smooth_losses = []
        prox_aux_losses = []
        prox_weight_means = []
        started = time.perf_counter()
        total_batches = max(1, math.ceil(len(order) / batch_size))
        log_every = max(1, math.ceil(total_batches / 10))
        prox_min_weight = current_prox_warmup_min_weight(args, epoch)
        for batch_idx, offset in enumerate(range(0, len(order), batch_size), start=1):
            batch_paths = [train_paths[index] for index in order[offset : offset + batch_size]]
            x_true, _ = load_batch(batch_paths, args.image_size, cdtype, device)
            noise_rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
            noise_rng.manual_seed(int(args.seed) + epoch * 1000 + offset)
            y = operator.measure(x_true, snr_db=args.snr_db, rng=noise_rng)
            with torch.no_grad():
                x0 = initializer.build(y, operator, cfg)
            x_hat, aux = model(
                x0,
                y,
                operator,
                robust_delta=args.robust_delta,
                prox_min_weight=prox_min_weight,
                return_aux=True,
            )
            recon_loss = reconstruction_loss(x_hat, x_true, args.eps, args.train_loss)
            prox_aux_loss = proximal_auxiliary_loss(aux["prox_outputs"], x_true, args.eps, args.train_loss)
            data_loss = amplitude_data_loss(x_hat, y, operator, args.eps)
            entropy_loss = -float(args.train_entropy_weight) * model.last_action_entropy
            smooth_loss = float(args.train_action_smooth_weight) * model.last_action_smoothness
            loss = (
                recon_loss
                + float(args.train_data_weight) * data_loss
                + float(args.prox_aux_weight) * prox_aux_loss
                + entropy_loss
                + smooth_loss
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            losses.append(float(loss.detach().item()))
            psnrs.append(float(compute_global_phase_psnr(x_hat.detach(), x_true)))
            recon_losses.append(float(recon_loss.detach().item()))
            data_losses.append(float(data_loss.detach().item()))
            entropy_losses.append(float(entropy_loss.detach().item()))
            smooth_losses.append(float(smooth_loss.detach().item()))
            prox_aux_losses.append(float(prox_aux_loss.detach().item()))
            prox_weight_means.append(
                float(torch.stack(aux["prox_weights"]).mean().detach().item()) if aux["prox_weights"] else 0.0
            )
            if batch_idx == 1 or batch_idx % log_every == 0 or batch_idx == total_batches:
                print(
                    f"[B13 train] epoch {epoch:03d}/{total_epochs:03d} "
                    f"batch {batch_idx:04d}/{total_batches:04d} "
                    f"loss={loss.detach().item():.5f} "
                    f"recon={recon_loss.detach().item():.5f} "
                    f"prox_aux={prox_aux_loss.detach().item():.5f} "
                    f"data={data_loss.detach().item():.5f} "
                    f"entropy={entropy_loss.detach().item():.5f} "
                    f"smooth={smooth_loss.detach().item():.5f} "
                    f"prox_w={prox_weight_means[-1]:.3f}",
                    flush=True,
                )

        row: dict[str, object] = {
            "epoch": float(epoch),
            "loss": float(mean(losses)) if losses else 0.0,
            "recon_loss": float(mean(recon_losses)) if recon_losses else 0.0,
            "prox_aux_loss": float(mean(prox_aux_losses)) if prox_aux_losses else 0.0,
            "prox_weight_mean": float(mean(prox_weight_means)) if prox_weight_means else 0.0,
            "prox_warmup_min_weight": float(prox_min_weight),
            "data_loss": float(mean(data_losses)) if data_losses else 0.0,
            "entropy_loss": float(mean(entropy_losses)) if entropy_losses else 0.0,
            "smooth_loss": float(mean(smooth_losses)) if smooth_losses else 0.0,
            "phase_psnr_db": float(mean(psnrs)) if psnrs else 0.0,
            "runtime_sec": float(time.perf_counter() - started),
        }
        if int(args.val_every) > 0 and (epoch == 1 or epoch % int(args.val_every) == 0 or epoch == total_epochs):
            row.update(evaluate_subset(args, model, operator, cfg, cdtype, device, int(args.val_samples)))
        history.append(row)
        print(
            f"[B13 train] epoch {epoch:03d} done "
            f"loss={row['loss']:.5f} train_psnr={row['phase_psnr_db']:.2f}dB "
            f"val_psnr={row.get('val_phase_psnr_db', float('nan')):.2f}dB "
            f"prox_aux={row['prox_aux_loss']:.5f} prox_w={row['prox_weight_mean']:.3f} "
            f"t={row['runtime_sec']:.1f}s",
            flush=True,
        )
        save_epoch_checkpoint(args, model, optimizer, checkpoint_path, cfg, history, total_epochs)
    return history


def write_rows_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_index",
        "image_path",
        "init_rel_error_phase_aligned",
        "init_phase_psnr_db",
        "init_measurement_residual",
        "rel_error_phase_aligned",
        "phase_psnr_db",
        "amplitude_error",
        "measurement_residual",
        "runtime_sec",
        "iterations",
        "figure_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def write_action_trace_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_index",
        "layer",
        "top_action",
        "step_size",
        "admm_rho",
        "raar_beta",
        "prox_strength",
        "residual_relax",
        "action_temperature",
        "action_top_k",
        *[f"weight_{name}" for name in ACTION_NAMES],
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    metric_names = [
        "init_rel_error_phase_aligned",
        "init_phase_psnr_db",
        "init_measurement_residual",
        "rel_error_phase_aligned",
        "phase_psnr_db",
        "amplitude_error",
        "measurement_residual",
        "runtime_sec",
    ]
    summary: dict[str, object] = {"num_samples": len(rows)}
    for name in metric_names:
        values = [float(row[name]) for row in rows]
        summary[f"{name}_mean"] = float(mean(values)) if values else None
        summary[f"{name}_std"] = float(pstdev(values)) if len(values) > 1 else 0.0
    return summary


def evaluate(
    args: argparse.Namespace,
    model: AgenticUnrolledNet,
    operator: CDPOperator,
    masks: torch.Tensor,
    cfg: CDPConfig,
    cdtype: torch.dtype,
    device: torch.device,
    training_history: list[dict[str, object]],
    checkpoint_path: Path,
) -> None:
    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = list_images(Path(args.data_dir).expanduser(), args.split)
    selected = paths[args.start_index : args.start_index + args.max_samples]
    if not selected:
        raise ValueError("No evaluation samples selected.")

    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    rows: list[dict[str, object]] = []
    action_rows: list[dict[str, object]] = []
    recon_dir = output_dir / "reconstructions"
    figure_dir = output_dir / "figures"
    if args.save_reconstructions:
        recon_dir.mkdir(parents=True, exist_ok=True)
    if args.save_figures:
        figure_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    batch_size = max(1, int(args.eval_batch_size))
    with torch.no_grad():
        for offset in range(0, len(selected), batch_size):
            batch_paths = selected[offset : offset + batch_size]
            sample_start = int(args.start_index) + offset
            x_true_batch, gt_gray_batch = load_phase_batch(batch_paths, args.image_size, cdtype, device)
            y_batch = observe_cdp_batch(x_true_batch, operator, args.snr_db, int(args.seed) + sample_start)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tic = time.perf_counter()
            x0_batch = initializer.build(y_batch, operator, cfg)
            x_hat_batch, actions = model(x0_batch, y_batch, operator, robust_delta=args.robust_delta, return_actions=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            batch_runtime_sec = time.perf_counter() - tic
            for action in actions:
                batch_index = int(action.get("batch_index", 0))
                action_copy = dict(action)
                action_copy.pop("batch_index", None)
                action_rows.append({"sample_index": int(sample_start + batch_index), **action_copy})

            for batch_index, path in enumerate(batch_paths):
                sample_index = sample_start + batch_index
                x_true = x_true_batch[batch_index : batch_index + 1]
                gt_gray = gt_gray_batch[batch_index : batch_index + 1]
                y = y_batch[batch_index : batch_index + 1]
                x0 = x0_batch[batch_index : batch_index + 1]
                x_hat = x_hat_batch[batch_index : batch_index + 1]
                x0_aligned = align_to_ground_truth(x0, x_true)
                x_hat_aligned = align_to_ground_truth(x_hat, x_true)
                row = {
                    "sample_index": int(sample_index),
                    "image_path": path.as_posix(),
                    "init_rel_error_phase_aligned": relative_error(x0_aligned, x_true, args.eps),
                    "init_phase_psnr_db": compute_global_phase_psnr(x0, x_true),
                    "init_measurement_residual": measurement_residual(x0, y, operator, args.eps),
                    "rel_error_phase_aligned": relative_error(x_hat_aligned, x_true, args.eps),
                    "phase_psnr_db": compute_global_phase_psnr(x_hat, x_true),
                    "amplitude_error": amplitude_error(x_hat, x_true, args.eps),
                    "measurement_residual": measurement_residual(x_hat, y, operator, args.eps),
                    "runtime_sec": float(batch_runtime_sec / max(1, len(batch_paths))),
                    "iterations": int(args.num_layers),
                    "figure_path": None,
                }
                if args.save_figures:
                    row["figure_path"] = save_sample_figure(
                        x_true=x_true,
                        observation=y,
                        x_init_aligned=x0_aligned,
                        x_hat_aligned=x_hat_aligned,
                        gt_gray=gt_gray,
                        row=row,
                        image_size=args.image_size,
                        output_dir=figure_dir,
                        title_prefix="B13 agentic unrolled",
                    )
                rows.append(row)
                if args.save_reconstructions:
                    sample_actions = [item for item in action_rows if int(item["sample_index"]) == int(sample_index)]
                    torch.save(
                        {
                            "x_true": x_true.detach().cpu(),
                            "x0": x0.detach().cpu(),
                            "x_hat": x_hat.detach().cpu(),
                            "x_hat_aligned": x_hat_aligned.detach().cpu(),
                            "y": y.detach().cpu(),
                            "actions": sample_actions,
                            "metrics": row,
                        },
                        recon_dir / f"sample_{sample_index:06d}.pt",
                    )
                print(f"[B13] {sample_index:06d} PSNR={row['phase_psnr_db']:.2f}dB")

    action_trace_path = output_dir / "action_trace.csv"
    write_action_trace_csv(action_rows, action_trace_path)
    report = {
        "baseline_id": "B13",
        "baseline_name": "agentic_unrolled",
        "description": "Trainable agentic unrolled baseline with sparse residual solver actions and a learned phase proximal trained from scratch.",
        "noise_model": f"snr_db={args.snr_db}",
        "pipeline": {
            "init": args.init,
            "solver": "topk_residual_action_update(stop, amplitude_flow, raar, admm, learned_prox)",
            "prior": "trainable_residual_unet_phase_proximal",
            "paper_alignment": (
                "Agentic-unrolled alternative to B12: no pretrained unrolling checkpoint; the action "
                "controller and proximal/filter block are trained end-to-end on the current benchmark."
            ),
        },
        "config": asdict(cfg),
        "learning": {
            "train_epochs": int(args.train_epochs),
            "max_train_samples": int(args.max_train_samples),
            "effective_train_samples": len(select_train_paths(args)),
            "train_batch_size": int(args.train_batch_size),
            "train_lr": float(args.train_lr),
            "train_loss": str(args.train_loss),
            "train_data_weight": float(args.train_data_weight),
            "prox_aux_weight": float(args.prox_aux_weight),
            "prox_warmup_epochs": int(args.prox_warmup_epochs),
            "prox_warmup_min_weight": float(args.prox_warmup_min_weight),
            "prox_delta_max": float(args.prox_delta_max),
            "action_top_k": int(args.action_top_k),
            "action_temperature": float(args.action_temperature),
            "residual_relax_max": float(args.residual_relax_max),
            "checkpoint": checkpoint_path.as_posix(),
            "history": training_history,
            "action_names": list(ACTION_NAMES),
        },
        "dataset": {"path": args.data_dir, "split": args.split, "num_selected_images": len(selected)},
        "mask_shape": list(masks.shape),
        "summary": summarize(rows),
        "rows": rows,
        "artifacts": {"action_trace_csv": action_trace_path.as_posix()},
    }
    write_json(report, output_dir / "report.json")
    write_rows_csv(rows, output_dir / "per_sample.csv")
    torch.save({"masks": masks.detach().cpu(), "config": asdict(cfg)}, output_dir / "operator_masks.pt")
    print(json.dumps(report["summary"], indent=2))


def main() -> None:
    args = build_parser().parse_args()
    device = resolve_device(args.device)
    dtype, cdtype = get_dtypes(args.precision)
    cfg = build_config(args, device)
    operator, masks = make_operator(args.image_size, args.num_masks, args.seed, dtype, cdtype, device, args.mask_design)
    model = AgenticUnrolledNet(
        image_size=args.image_size,
        num_layers=args.num_layers,
        hidden_dim=args.hidden_dim,
        prox_channels=args.prox_channels,
        step_range=(args.step_size_min, args.step_size_max),
        rho_range=(args.rho_min, args.rho_max),
        beta_range=(args.raar_beta_min, args.raar_beta_max),
        prox_strength_max=args.prox_strength_max,
        prox_delta_max=args.prox_delta_max,
        action_top_k=args.action_top_k,
        action_temperature=args.action_temperature,
        residual_relax_max=args.residual_relax_max,
        eps=args.eps,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.train_lr, weight_decay=args.train_weight_decay)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else Path(args.save_dir) / "checkpoint.pt"
    loaded = False
    partial_loaded = False
    history: list[dict[str, object]] = []
    if not (args.retrain and not args.eval_only):
        loaded, history, partial_loaded = maybe_load_checkpoint(model, optimizer, checkpoint_path, device)
    if args.eval_only and not loaded:
        raise FileNotFoundError(f"--eval-only requested but no compatible checkpoint was loaded from {checkpoint_path}.")
    if args.eval_only and partial_loaded:
        raise RuntimeError(
            "The checkpoint only partially matches the current B13 architecture. "
            "Train or fine-tune it before using --eval-only."
        )
    if loaded:
        status = "partial warm start" if partial_loaded else f"last_completed_epoch={last_completed_epoch(history)}"
        print(f"[B13] loaded checkpoint: {checkpoint_path} ({status})", flush=True)
    if args.eval_only:
        print("[B13] eval-only mode: skipping training.", flush=True)
    else:
        if args.retrain:
            print("[B13] --retrain set: training from scratch.", flush=True)
            history = []
            start_epoch = 1
            end_epoch = int(args.train_epochs)
        elif loaded:
            completed_epoch = last_completed_epoch(history)
            start_epoch = completed_epoch + 1
            if int(args.extra_train_epochs) > 0:
                end_epoch = completed_epoch + int(args.extra_train_epochs)
            else:
                end_epoch = int(args.train_epochs)
            print(
                f"[B13] continuing training from loaded checkpoint: "
                f"start_epoch={start_epoch}, target_epoch={end_epoch}.",
                flush=True,
            )
        else:
            print("[B13] training from scratch.", flush=True)
            start_epoch = 1
            end_epoch = int(args.train_epochs)
        if start_epoch <= end_epoch:
            history = train_model(
                args,
                model,
                optimizer,
                operator,
                cfg,
                dtype,
                cdtype,
                device,
                checkpoint_path,
                initial_history=history,
                start_epoch=start_epoch,
                end_epoch=end_epoch,
            )
            save_checkpoint(
                model,
                optimizer,
                checkpoint_path,
                {
                    "history": history,
                    "config": asdict(cfg),
                    "last_completed_epoch": last_completed_epoch(history),
                    "total_requested_epochs": int(end_epoch),
                },
            )
        else:
            print(
                f"[B13] checkpoint already has {last_completed_epoch(history)} completed epochs; "
                "skipping training. Use --extra-train-epochs N or --train-epochs with a larger total.",
                flush=True,
            )
    evaluate(args, model, operator, masks, cfg, cdtype, device, history, checkpoint_path)


if __name__ == "__main__":
    main()
