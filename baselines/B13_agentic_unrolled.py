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
    make_operator,
    measurement_residual,
    observe_cdp,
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
    parser.add_argument("--mask-design", type=str, default="binary_j", choices=["gaussian", "uniform_phase", "binary_j"])
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=10000, help="Use all train images when set to 0.")
    parser.add_argument("--train-start-index", type=int, default=0)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--train-epochs", type=int, default=20)
    parser.add_argument("--train-lr", type=float, default=2e-4)
    parser.add_argument("--train-weight-decay", type=float, default=1e-5)
    parser.add_argument("--train-data-weight", type=float, default=0.02)
    parser.add_argument("--train-entropy-weight", type=float, default=1e-3)
    parser.add_argument("--train-action-smooth-weight", type=float, default=1e-3)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--val-samples", type=int, default=10)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--prox-channels", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--init", type=str, default="truncated_spectral", choices=["truncated_spectral", "bregman_spectral"])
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
    parser.add_argument("--step-size-max", type=float, default=0.08)
    parser.add_argument("--rho-min", type=float, default=0.01)
    parser.add_argument("--rho-max", type=float, default=5.0)
    parser.add_argument("--raar-beta-min", type=float, default=0.25)
    parser.add_argument("--raar-beta-max", type=float, default=0.85)
    parser.add_argument("--prox-strength-max", type=float, default=0.25)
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


def amplitude_data_loss(x_hat: torch.Tensor, y: torch.Tensor, operator: CDPOperator, eps: float) -> torch.Tensor:
    pred = operator.field(x_hat).abs()
    target = torch.sqrt(y.clamp_min(0.0) + eps)
    return (pred - target).square().mean()


class AgenticProximal(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, 1, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, grad: torch.Tensor, image_size: int, strength: torch.Tensor, eps: float) -> torch.Tensor:
        phase = torch.angle(x.reshape(x.shape[0], image_size, image_size))
        grad_img = grad.reshape(grad.shape[0], image_size, image_size)
        features = torch.stack(
            [
                torch.cos(phase),
                torch.sin(phase),
                grad_img.real,
                grad_img.imag,
            ],
            dim=1,
        )
        delta = 0.35 * torch.tanh(self.net(features)).squeeze(1).reshape(x.shape[0], -1)
        return torch.exp(1j * (phase.reshape(x.shape[0], -1) + strength.reshape(-1, 1) * delta)).to(x.dtype)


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
        eps: float,
    ):
        super().__init__()
        self.image_size = int(image_size)
        self.num_layers = int(num_layers)
        self.step_min, self.step_max = step_range
        self.rho_min, self.rho_max = rho_range
        self.beta_min, self.beta_max = beta_range
        self.prox_strength_max = float(prox_strength_max)
        self.eps = float(eps)
        self.controller = nn.Sequential(
            nn.Linear(7, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.action_head = nn.Linear(hidden_dim, len(ACTION_NAMES))
        self.param_head = nn.Linear(hidden_dim, 4)
        self.prox = AgenticProximal(prox_channels)
        self.last_action_entropy = torch.tensor(0.0)
        self.last_action_smoothness = torch.tensor(0.0)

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
    ):
        x = stable_unit(x0, self.eps)
        x_prev = x
        z = operator.field(x).detach()
        dual = torch.zeros_like(z)
        action_rows = []
        prev_weights: torch.Tensor | None = None
        entropy_terms = []
        smooth_terms = []

        for layer in range(self.num_layers):
            grad_amp = self._amplitude_grad(x, y, operator)
            grad_rob = self._robust_grad(x, y, operator, robust_delta)
            grad = 0.5 * (grad_amp + grad_rob)
            obs = self._obs(x, x_prev, y, operator, grad, layer)
            feat = self.controller(torch.nan_to_num(obs, nan=0.0, posinf=1e3, neginf=-1e3))
            weights = torch.softmax(self.action_head(feat), dim=-1)
            entropy_terms.append(-(weights * torch.log(weights.clamp_min(self.eps))).sum(dim=-1).mean())
            if prev_weights is not None:
                smooth_terms.append((weights - prev_weights).square().mean())
            params = torch.sigmoid(self.param_head(feat))
            step = self.step_min * (self.step_max / self.step_min) ** params[:, 0]
            rho = self.rho_min * (self.rho_max / self.rho_min) ** params[:, 1]
            beta = self.beta_min + (self.beta_max - self.beta_min) * params[:, 2]
            prox_strength = self.prox_strength_max * params[:, 3]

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

            x_prox = self.prox(x, grad, self.image_size, prox_strength, self.eps)
            candidates = torch.stack([x, x_af, x_raar, x_admm, x_prox], dim=-1)
            x_next = stable_unit((candidates * weights.unsqueeze(1)).sum(dim=-1), self.eps)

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

        return (x, action_rows) if return_actions else x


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


def maybe_load_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, checkpoint: Path, device: torch.device) -> tuple[bool, list[dict[str, object]]]:
    if not checkpoint.exists():
        return False, []
    payload = torch.load(checkpoint, map_location=device)
    state_dict = payload.get("model_state_dict", payload.get("model", payload))
    model.load_state_dict(state_dict)
    if "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    metadata = payload.get("metadata", {})
    history = metadata.get("history", []) if isinstance(metadata, dict) else []
    return True, history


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
) -> None:
    epoch = int(float(history[-1]["epoch"])) if history else 0
    metadata = {
        "history": history,
        "config": asdict(cfg),
        "last_completed_epoch": epoch,
        "total_requested_epochs": int(args.train_epochs),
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
            "total_requested_epochs": int(args.train_epochs),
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
    with torch.no_grad():
        for sample_index, path in enumerate(selected, start=args.start_index):
            x_true, _ = load_phase_object(path, args.image_size, cdtype, device)
            y = observe_cdp(x_true, operator, args.snr_db, args.seed + sample_index)
            x0 = initializer.build(y, operator, cfg)
            x_hat = model(x0, y, operator, robust_delta=args.robust_delta)
            psnrs.append(float(compute_global_phase_psnr(x_hat, x_true)))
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
) -> list[dict[str, object]]:
    del dtype
    train_paths = select_train_paths(args)
    if not train_paths:
        raise ValueError("No training samples selected.")
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    history: list[dict[str, object]] = []
    batch_size = max(1, int(args.train_batch_size))
    total_epochs = int(args.train_epochs)
    model.train()
    print(f"[B13 train] using {len(train_paths)} images from split={args.train_split}", flush=True)

    for epoch in range(1, total_epochs + 1):
        generator = torch.Generator()
        generator.manual_seed(int(args.seed) + epoch)
        order = torch.randperm(len(train_paths), generator=generator).tolist()
        losses = []
        psnrs = []
        recon_losses = []
        data_losses = []
        entropy_losses = []
        smooth_losses = []
        started = time.perf_counter()
        total_batches = max(1, math.ceil(len(order) / batch_size))
        log_every = max(1, math.ceil(total_batches / 10))
        for batch_idx, offset in enumerate(range(0, len(order), batch_size), start=1):
            batch_paths = [train_paths[index] for index in order[offset : offset + batch_size]]
            x_true, _ = load_batch(batch_paths, args.image_size, cdtype, device)
            noise_rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
            noise_rng.manual_seed(int(args.seed) + epoch * 1000 + offset)
            y = operator.measure(x_true, snr_db=args.snr_db, rng=noise_rng)
            with torch.no_grad():
                x0 = initializer.build(y, operator, cfg)
            x_hat = model(x0, y, operator, robust_delta=args.robust_delta)
            recon_loss = phase_correlation_loss(x_hat, x_true, args.eps)
            data_loss = amplitude_data_loss(x_hat, y, operator, args.eps)
            entropy_loss = -float(args.train_entropy_weight) * model.last_action_entropy
            smooth_loss = float(args.train_action_smooth_weight) * model.last_action_smoothness
            loss = recon_loss + float(args.train_data_weight) * data_loss + entropy_loss + smooth_loss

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
            if batch_idx == 1 or batch_idx % log_every == 0 or batch_idx == total_batches:
                print(
                    f"[B13 train] epoch {epoch:03d}/{total_epochs:03d} "
                    f"batch {batch_idx:04d}/{total_batches:04d} "
                    f"loss={loss.detach().item():.5f} "
                    f"recon={recon_loss.detach().item():.5f} "
                    f"data={data_loss.detach().item():.5f} "
                    f"entropy={entropy_loss.detach().item():.5f} "
                    f"smooth={smooth_loss.detach().item():.5f}",
                    flush=True,
                )

        row: dict[str, object] = {
            "epoch": float(epoch),
            "loss": float(mean(losses)) if losses else 0.0,
            "recon_loss": float(mean(recon_losses)) if recon_losses else 0.0,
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
            f"t={row['runtime_sec']:.1f}s",
            flush=True,
        )
        save_epoch_checkpoint(args, model, optimizer, checkpoint_path, cfg, history)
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
    with torch.no_grad():
        for sample_index, path in enumerate(selected, start=args.start_index):
            x_true, gt_gray = load_phase_object(path, args.image_size, cdtype, device)
            y = observe_cdp(x_true, operator, args.snr_db, args.seed + sample_index)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tic = time.perf_counter()
            x0 = initializer.build(y, operator, cfg)
            x_hat, actions = model(x0, y, operator, robust_delta=args.robust_delta, return_actions=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            runtime_sec = time.perf_counter() - tic

            x0_aligned = align_to_ground_truth(x0, x_true)
            x_hat_aligned = align_to_ground_truth(x_hat, x_true)
            row = {
                "sample_index": int(sample_index),
                "image_path": path.as_posix(),
                "init_rel_error_phase_aligned": relative_error(x0, x_true, args.eps),
                "init_phase_psnr_db": compute_global_phase_psnr(x0, x_true),
                "init_measurement_residual": measurement_residual(x0, y, operator, args.eps),
                "rel_error_phase_aligned": relative_error(x_hat, x_true, args.eps),
                "phase_psnr_db": compute_global_phase_psnr(x_hat, x_true),
                "amplitude_error": amplitude_error(x_hat, x_true, args.eps),
                "measurement_residual": measurement_residual(x_hat, y, operator, args.eps),
                "runtime_sec": float(runtime_sec),
                "iterations": int(args.num_layers),
                "figure_path": None,
            }
            for action in actions:
                action_rows.append({"sample_index": int(sample_index), **action})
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
                torch.save(
                    {
                        "x_true": x_true.detach().cpu(),
                        "x0": x0.detach().cpu(),
                        "x_hat": x_hat.detach().cpu(),
                        "x_hat_aligned": x_hat_aligned.detach().cpu(),
                        "y": y.detach().cpu(),
                        "actions": actions,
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
        "description": "Trainable agentic unrolled baseline with soft solver actions and a learned proximal/filter prior trained from scratch.",
        "noise_model": f"snr_db={args.snr_db}",
        "pipeline": {
            "init": args.init,
            "solver": "soft_action_mixture(stop, amplitude_flow, raar, admm, learned_prox)",
            "prior": "trainable_small_phase_proximal",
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
            "train_data_weight": float(args.train_data_weight),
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
        eps=args.eps,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.train_lr, weight_decay=args.train_weight_decay)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else Path(args.save_dir) / "checkpoint.pt"
    loaded = False if args.retrain and not args.eval_only else maybe_load_checkpoint(model, optimizer, checkpoint_path, device)[0]
    history: list[dict[str, object]] = []
    if args.eval_only and not loaded:
        raise FileNotFoundError(f"--eval-only requested but no compatible checkpoint was loaded from {checkpoint_path}.")
    if loaded:
        print(f"[B13] loaded checkpoint: {checkpoint_path}", flush=True)
    if args.eval_only:
        print("[B13] eval-only mode: skipping training.", flush=True)
    else:
        if args.retrain:
            print("[B13] --retrain set: training from scratch.", flush=True)
        elif loaded:
            print("[B13] continuing training from loaded checkpoint.", flush=True)
        else:
            print("[B13] training from scratch.", flush=True)
        history = train_model(args, model, optimizer, operator, cfg, dtype, cdtype, device, checkpoint_path)
        save_checkpoint(model, optimizer, checkpoint_path, {"history": history, "config": asdict(cfg)})
    evaluate(args, model, operator, masks, cfg, cdtype, device, history, checkpoint_path)


if __name__ == "__main__":
    main()
