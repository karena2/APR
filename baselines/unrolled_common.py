from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.common import (
    amplitude_error,
    list_images,
    load_phase_batch,
    load_phase_object,
    make_operator,
    measurement_residual,
    observe_cdp,
    observe_cdp_batch,
    relative_error,
    resolve_device,
    save_sample_figure,
)
from blocks.init import bregman_spectral as _bregman_spectral  # noqa: F401
from blocks.init import truncated_spectral as _truncated_spectral  # noqa: F401
from blocks.init.base import INITIALIZER_REGISTRY
from blocks.solvers.common import project_unit_modulus
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from utils.common import get_dtypes
from utils.io import write_json
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr
from utils.prior_backbones import import_deepinv_symbol

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm is a display convenience only.
    tqdm = None


def softplus_param(value: float) -> torch.Tensor:
    value = max(float(value), 1e-8)
    return torch.log(torch.expm1(torch.as_tensor(value, dtype=torch.float32)))


def progress_iter(iterable, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, **kwargs)


def phase_correlation_loss(x_hat: torch.Tensor, x_true: torch.Tensor, eps: float) -> torch.Tensor:
    xh = x_hat.reshape(x_hat.shape[0], -1)
    xt = x_true.reshape(x_true.shape[0], -1)
    inner = torch.sum(torch.conj(xt) * xh, dim=1).abs()
    denom = torch.linalg.norm(xh, dim=1).clamp_min(eps) * torch.linalg.norm(xt, dim=1).clamp_min(eps)
    return (1.0 - inner / denom).mean()


def amplitude_data_loss(x_hat: torch.Tensor, y: torch.Tensor, operator: CDPOperator) -> torch.Tensor:
    return (operator.field(x_hat).abs() - torch.sqrt(y.clamp_min(0.0))).square().mean()


def stable_unit_projection(x: torch.Tensor, eps: float, detach_magnitude: bool = False) -> torch.Tensor:
    magnitude = x.abs()
    if detach_magnitude:
        magnitude = magnitude.detach()
    return x / magnitude.clamp_min(eps)


def stable_complex_direction(field: torch.Tensor, eps: float, detach_magnitude: bool = False) -> torch.Tensor:
    magnitude = field.abs()
    if detach_magnitude:
        magnitude = magnitude.detach()
    return field / magnitude.clamp_min(eps)


class SmallComplexDenoiser(nn.Module):
    """Small learned phase-domain proximal block used by the unrolled baselines."""

    def __init__(self, image_size: int, channels: int = 32, depth: int = 3, residual_scale: float = 0.1):
        super().__init__()
        self.image_size = int(image_size)
        self.residual_scale = float(residual_scale)
        layers: list[nn.Module] = [nn.Conv2d(2, channels, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(max(0, int(depth) - 2)):
            layers.extend([nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True)])
        layers.append(nn.Conv2d(channels, 2, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, eps: float) -> torch.Tensor:
        bsz = x.shape[0]
        image = x.reshape(bsz, self.image_size, self.image_size)
        rep = torch.stack((image.real, image.imag), dim=1)
        rep = rep + self.residual_scale * self.net(rep)
        out = torch.complex(rep[:, 0], rep[:, 1]).reshape(bsz, -1)
        return project_unit_modulus(out, eps)


class FrozenDRUNetDenoiser(nn.Module):
    """Frozen pretrained DRUNet proximal block for phase-domain unrolling."""

    def __init__(
        self,
        image_size: int,
        pretrained: str | None = "download",
        sigma: float = 0.02,
        max_batch: int = 4,
        domain: str = "phase",
    ):
        super().__init__()
        self.image_size = int(image_size)
        self.sigma = float(sigma)
        self.max_batch = max(1, int(max_batch))
        self.domain = str(domain)
        if self.domain not in {"phase", "cossin"}:
            raise ValueError("DRUNet unrolled denoiser domain must be 'phase' or 'cossin'.")

        pretrained_arg = None if pretrained is None or str(pretrained).strip().lower() in {"", "none", "null"} else pretrained
        channels = 1 if self.domain == "phase" else 3
        DRUNet = import_deepinv_symbol("deepinv.models.drunet", "DRUNet")
        self.model = DRUNet(in_channels=channels, out_channels=channels, pretrained=pretrained_arg)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()
        return self

    def _phase_representation(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        phase = torch.angle(x.reshape(bsz, self.image_size, self.image_size))
        if self.domain == "phase":
            return ((phase + math.pi) / (2.0 * math.pi)).unsqueeze(1).clamp(0.0, 1.0)
        cos = (torch.cos(phase) + 1.0) * 0.5
        sin = (torch.sin(phase) + 1.0) * 0.5
        zeros = torch.zeros_like(cos)
        return torch.stack((cos, sin, zeros), dim=1).clamp(0.0, 1.0)

    def _representation_to_complex(self, rep: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if self.domain == "phase":
            phase = rep[:, 0].clamp(0.0, 1.0) * (2.0 * math.pi) - math.pi
        else:
            cos = rep[:, 0].clamp(0.0, 1.0) * 2.0 - 1.0
            sin = rep[:, 1].clamp(0.0, 1.0) * 2.0 - 1.0
            phase = torch.atan2(sin, cos)
        out = torch.polar(torch.ones_like(phase), phase).reshape(rep.shape[0], -1)
        return out.to(dtype=dtype)

    def forward(self, x: torch.Tensor, eps: float) -> torch.Tensor:
        del eps
        rep = self._phase_representation(x)
        param = next(self.model.parameters())
        rep = rep.to(device=param.device, dtype=param.dtype)
        chunks = []
        with torch.no_grad():
            for chunk in rep.split(self.max_batch, dim=0):
                chunks.append(self.model(chunk, sigma=self.sigma).clamp(0.0, 1.0))
        rep_out = torch.cat(chunks, dim=0).to(device=x.device, dtype=x.real.dtype)
        return self._representation_to_complex(rep_out, x.dtype)


def build_unrolled_denoiser(
    kind: str,
    image_size: int,
    channels: int,
    drunet_pretrained: str | None,
    drunet_sigma: float,
    drunet_max_batch: int,
    drunet_domain: str,
) -> nn.Module | None:
    kind = str(kind).strip().lower()
    if kind in {"none", "off", "identity"}:
        return None
    if kind in {"small", "small_cnn", "learned"}:
        return SmallComplexDenoiser(image_size, channels=channels)
    if kind in {"drunet", "frozen_drunet", "pretrained_drunet"}:
        return FrozenDRUNetDenoiser(
            image_size=image_size,
            pretrained=drunet_pretrained,
            sigma=drunet_sigma,
            max_batch=drunet_max_batch,
            domain=drunet_domain,
        )
    raise ValueError(f"Unknown unrolled denoiser: {kind}")


class UnrolledAmplitudeFlowNet(nn.Module):
    """UPR-style unfolded amplitude-flow network with learned per-layer weights."""

    def __init__(
        self,
        image_size: int,
        num_layers: int,
        init_step: float = 0.25,
        init_tau: float = 0.2,
        use_prior: bool = True,
        channels: int = 32,
        denoiser_kind: str = "drunet",
        drunet_pretrained: str | None = "download",
        drunet_sigma: float = 0.02,
        drunet_max_batch: int = 4,
        drunet_domain: str = "phase",
        detach_projection_grad: bool = False,
    ):
        super().__init__()
        self.image_size = int(image_size)
        self.num_layers = int(num_layers)
        self.detach_projection_grad = bool(detach_projection_grad)
        self.raw_steps = nn.Parameter(torch.stack([softplus_param(init_step) for _ in range(self.num_layers)]))
        self.raw_taus = nn.Parameter(torch.stack([softplus_param(init_tau) for _ in range(self.num_layers)]))
        self.raw_prior = nn.Parameter(torch.full((self.num_layers,), -3.0))
        self.denoiser = (
            build_unrolled_denoiser(
                denoiser_kind,
                image_size,
                channels,
                drunet_pretrained,
                drunet_sigma,
                drunet_max_batch,
                drunet_domain,
            )
            if use_prior
            else None
        )

    def forward(self, y: torch.Tensor, operator: CDPOperator, x0: torch.Tensor, eps: float) -> torch.Tensor:
        x = stable_unit_projection(x0, eps, detach_magnitude=self.detach_projection_grad)
        sqrt_y = torch.sqrt(y.clamp_min(0.0))
        y_mean = y.reshape(y.shape[0], -1).mean(dim=1, keepdim=True).reshape(y.shape[0], 1, 1, 1).clamp_min(eps)
        for layer in range(self.num_layers):
            field = operator.field(x)
            amp = field.abs()
            direction = stable_complex_direction(field, eps, detach_magnitude=self.detach_projection_grad)
            tau = F.softplus(self.raw_taus[layer]).to(y.dtype)
            weight = (y / (y + tau * y_mean + eps)).clamp(0.05, 1.0)
            grad = operator.field_adjoint((weight * (amp - sqrt_y)).to(operator.cdtype) * direction)
            grad_norm = torch.linalg.norm(grad, dim=1, keepdim=True).clamp_min(eps)
            step = F.softplus(self.raw_steps[layer]).to(grad.real.dtype)
            x = stable_unit_projection(x - step * grad / grad_norm, eps, detach_magnitude=self.detach_projection_grad)
            if self.denoiser is not None:
                lam = 0.25 * torch.sigmoid(self.raw_prior[layer]).to(grad.real.dtype)
                x_prior = self.denoiser(x, eps)
                x = stable_unit_projection((1.0 - lam) * x + lam * x_prior, eps, detach_magnitude=self.detach_projection_grad)
        return x


class HIONetStyleAPNet(nn.Module):
    """HIONet-style unfolded alternating projection network with learned object prior."""

    def __init__(
        self,
        image_size: int,
        num_layers: int,
        init_beta: float = 0.8,
        channels: int = 32,
        denoiser_kind: str = "drunet",
        drunet_pretrained: str | None = "download",
        drunet_sigma: float = 0.02,
        drunet_max_batch: int = 4,
        drunet_domain: str = "phase",
    ):
        super().__init__()
        self.image_size = int(image_size)
        self.num_layers = int(num_layers)
        beta_logit = math.log(float(init_beta) / (1.0 - float(init_beta)))
        self.raw_beta = nn.Parameter(torch.full((self.num_layers,), beta_logit))
        self.raw_prior = nn.Parameter(torch.full((self.num_layers,), -2.5))
        self.denoiser = build_unrolled_denoiser(
            denoiser_kind,
            image_size,
            channels,
            drunet_pretrained,
            drunet_sigma,
            drunet_max_batch,
            drunet_domain,
        )

    def forward(self, y: torch.Tensor, operator: CDPOperator, x0: torch.Tensor, eps: float) -> torch.Tensor:
        x = project_unit_modulus(x0, eps)
        sqrt_y = torch.sqrt(y.clamp_min(0.0))
        for layer in range(self.num_layers):
            field = operator.field(x)
            direction = field / field.abs().clamp_min(eps)
            x_data = project_unit_modulus(operator.field_adjoint(sqrt_y.to(operator.cdtype) * direction), eps)
            if self.denoiser is None:
                x_proj = x_data
            else:
                x_prior = self.denoiser(x_data, eps)
                prior_weight = 0.35 * torch.sigmoid(self.raw_prior[layer]).to(x.real.dtype)
                x_proj = project_unit_modulus((1.0 - prior_weight) * x_data + prior_weight * x_prior, eps)
            beta = torch.sigmoid(self.raw_beta[layer]).to(x.real.dtype)
            x = project_unit_modulus(beta * x_proj + (1.0 - beta) * x, eps)
        return x


class SingleSnapshotMaskNet(nn.Module):
    """Fixed-mask unrolled PR with one or more random phase masks."""

    def __init__(
        self,
        image_size: int,
        dtype: torch.dtype,
        cdtype: torch.dtype,
        device: torch.device,
        num_masks: int,
        num_layers: int,
        seed: int,
        init_step: float = 0.25,
        channels: int = 32,
        denoiser_kind: str = "drunet",
        drunet_pretrained: str | None = "download",
        drunet_sigma: float = 0.02,
        drunet_max_batch: int = 4,
        drunet_domain: str = "phase",
        masks: torch.Tensor | None = None,
    ):
        super().__init__()
        self.image_size = int(image_size)
        self.dtype = dtype
        self.cdtype = cdtype
        self.device_ref = device
        self.num_masks = int(num_masks)
        if masks is None:
            rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
            rng.manual_seed(int(seed))
            mask = torch.empty((self.num_masks, image_size, image_size), dtype=dtype, device=device).uniform_(
                -math.pi, math.pi, generator=rng
            )
        else:
            mask = masks.to(device=device, dtype=dtype)
            if tuple(mask.shape) != (self.num_masks, image_size, image_size):
                raise ValueError(
                    f"Expected masks with shape {(self.num_masks, image_size, image_size)}, got {tuple(mask.shape)}."
                )
        self.register_buffer("fixed_mask_phase", mask)
        self.reconstructor = UnrolledAmplitudeFlowNet(
            image_size=image_size,
            num_layers=num_layers,
            init_step=init_step,
            init_tau=0.25,
            use_prior=True,
            channels=channels,
            denoiser_kind=denoiser_kind,
            drunet_pretrained=drunet_pretrained,
            drunet_sigma=drunet_sigma,
            drunet_max_batch=drunet_max_batch,
            drunet_domain=drunet_domain,
            detach_projection_grad=True,
        )

    @property
    def mask_phase(self) -> torch.Tensor:
        return self.fixed_mask_phase

    def phase_masks(self) -> torch.Tensor:
        return torch.remainder(self.fixed_mask_phase + math.pi, 2.0 * math.pi) - math.pi

    def operator(self) -> CDPOperator:
        return CDPOperator(self.phase_masks(), dtype=self.dtype, cdtype=self.cdtype, device=self.device_ref, normalize=True)

    def initial_estimate(self, y: torch.Tensor, operator: CDPOperator, eps: float) -> torch.Tensor:
        amp = torch.sqrt(y.clamp_min(0.0))
        x0 = operator.field_adjoint(amp.to(operator.cdtype))
        return stable_unit_projection(x0, eps, detach_magnitude=True)

    def forward(self, x_true: torch.Tensor, snr_db: float | None, seed: int, eps: float) -> tuple[torch.Tensor, torch.Tensor, CDPOperator]:
        operator = self.operator()
        rng = torch.Generator(device=x_true.device) if x_true.is_cuda else torch.Generator()
        rng.manual_seed(int(seed))
        y = operator.measure(x_true, snr_db=snr_db, rng=rng)
        x0 = self.initial_estimate(y, operator, eps)
        return self.reconstructor(y, operator, x0, eps), y, operator

    def reconstruct(self, y: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, CDPOperator]:
        operator = self.operator()
        x0 = self.initial_estimate(y, operator, eps)
        return self.reconstructor(y, operator, x0, eps), x0, operator


def build_config(args, device: torch.device, baseline_id: str, init: str, solver: str, prior: str) -> CDPConfig:
    return CDPConfig(
        init=init,
        solver=solver,
        likelihood="amplitude",
        prior=prior,
        image_size=args.image_size,
        num_masks=args.num_masks,
        mask_type=getattr(args, "mask_design", "uniform_phase"),
        max_iters=args.num_layers,
        step_size=args.init_step_size,
        init_power_iters=args.init_power_iters,
        init_project=True,
        init_bregman_divergence=getattr(args, "init_bregman_divergence", "l2"),
        init_bregman_tail=getattr(args, "init_bregman_tail", "upper"),
        init_bregman_keep_frac=getattr(args, "init_bregman_keep_frac", 0.5),
        init_bregman_clip_quantile=getattr(args, "init_bregman_clip_quantile", 1.0),
        init_truncated_spectral_alpha=args.init_truncated_spectral_alpha,
        init_truncated_kernel_size=args.init_truncated_kernel_size,
        init_truncated_sigma=args.init_truncated_sigma,
        prior_strength=args.train_data_weight,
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


def load_batch(paths: list[Path], image_size: int, cdtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    xs = []
    grays = []
    for path in paths:
        x, gray = load_phase_object(path, image_size, cdtype, device)
        xs.append(x)
        grays.append(gray)
    return torch.cat(xs, dim=0), torch.cat(grays, dim=0)


def select_train_paths(args) -> list[Path]:
    train_paths = list_images(Path(args.data_dir).expanduser(), args.train_split)
    start = max(0, int(args.train_start_index))
    train_paths = train_paths[start:]
    max_train = int(args.max_train_samples)
    if max_train > 0:
        train_paths = train_paths[:max_train]
    return train_paths


def _format_duration(seconds: float) -> str:
    seconds_int = max(0, int(seconds))
    hours, rem = divmod(seconds_int, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


def _print_train_progress(
    *,
    epoch: int,
    total_epochs: int,
    batch: int,
    total_batches: int,
    loss: float,
    psnr: float | None,
    started_at: float,
    batch_psnr: float | None = None,
    init_psnr: float | None = None,
    final: bool = False,
) -> None:
    total_batches = max(1, int(total_batches))
    batch = min(max(0, int(batch)), total_batches)
    elapsed = time.perf_counter() - started_at
    eta = 0.0 if batch == 0 else elapsed * (total_batches - batch) / max(1, batch)
    psnr_text = "" if psnr is None else f" avg_psnr={psnr:.2f}dB"
    if batch_psnr is not None:
        psnr_text += f" batch_psnr={batch_psnr:.2f}dB"
    if init_psnr is not None:
        psnr_text += f" init={init_psnr:.2f}dB"
        compare_psnr = batch_psnr if batch_psnr is not None else psnr
        if compare_psnr is not None:
            psnr_text += f" delta={compare_psnr - init_psnr:+.2f}dB"
    if final:
        message = (
            f"[train] epoch {epoch:03d}/{total_epochs:03d} done "
            f"loss={loss:.6f}{psnr_text} elapsed={_format_duration(elapsed)}"
        )
    else:
        message = (
            f"[train] epoch {epoch:03d}/{total_epochs:03d} "
            f"{batch:>4d}/{total_batches:<4d} "
            f"loss={loss:.6f}{psnr_text} eta={_format_duration(eta)}"
        )
    print(message, flush=True)


def maybe_load_checkpoint(model: nn.Module, checkpoint: str, device: torch.device) -> bool:
    if not checkpoint:
        return False
    path = Path(checkpoint).expanduser()
    if not path.exists():
        return False
    payload = torch.load(path, map_location=device)
    state_dict = payload.get("model", payload)
    if hasattr(model, "fixed_mask_phase") and "fixed_mask_phase" in state_dict:
        expected_mask = model.fixed_mask_phase.detach().to(device=device)
        checkpoint_mask = state_dict["fixed_mask_phase"].detach().to(device=device, dtype=expected_mask.dtype)
        masks_match = tuple(checkpoint_mask.shape) == tuple(expected_mask.shape) and torch.allclose(
            checkpoint_mask,
            expected_mask,
            rtol=0.0,
            atol=1e-7,
        )
        if not masks_match:
            print(
                f"[checkpoint] skipped incompatible checkpoint {path}: fixed masks do not match "
                "--mask-design/--seed/--num-masks.",
                flush=True,
            )
            return False
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as exc:
        print(f"[checkpoint] skipped incompatible checkpoint {path}: {exc}", flush=True)
        return False
    return True


def save_checkpoint(model: nn.Module, checkpoint: Path, metadata: dict[str, object]) -> None:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "metadata": metadata}, checkpoint)


def _has_nonfinite_parameters(module: nn.Module) -> bool:
    return any(not torch.isfinite(parameter).all().item() for parameter in module.parameters())


def _warn_skipped_batch(epoch: int, batch_number: int, reason: str) -> None:
    print(f"\n[train] skipped epoch {epoch:03d} batch {batch_number:04d}: {reason}", flush=True)


def _clone_trainable_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    }


def _restore_trainable_state(module: nn.Module, state: dict[str, torch.Tensor]) -> None:
    if not state:
        return
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if parameter.requires_grad and name in state:
                parameter.copy_(state[name].to(device=parameter.device, dtype=parameter.dtype))


def _mark_selected_epoch(history: list[dict[str, float]], selected_epoch: int) -> None:
    for row in history:
        row["selected_checkpoint"] = 1.0 if int(row.get("epoch", -1)) == int(selected_epoch) else 0.0


def _fixed_operator_monitor(
    args,
    model: nn.Module,
    operator: CDPOperator,
    initializer,
    cfg: CDPConfig,
    monitor_paths: list[Path],
    cdtype,
    device,
) -> dict[str, float]:
    if not monitor_paths:
        return {}
    was_training = model.training
    model.eval()
    batch_size = max(1, int(args.train_batch_size))
    init_psnr_sum = 0.0
    psnr_sum = 0.0
    samples_seen = 0
    try:
        with torch.no_grad():
            for offset in range(0, len(monitor_paths), batch_size):
                batch_paths = monitor_paths[offset : offset + batch_size]
                x_true, _ = load_batch(batch_paths, args.image_size, cdtype, device)
                rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
                rng.manual_seed(int(args.seed) + 900_000 + offset)
                y = operator.measure(x_true, snr_db=args.snr_db, rng=rng)
                x0 = initializer.build(y, operator, cfg)
                x_hat = model(y, operator, x0, float(args.eps))
                batch_count = int(x_true.shape[0])
                init_psnr_sum += compute_global_phase_psnr(x0.detach(), x_true) * batch_count
                psnr_sum += compute_global_phase_psnr(x_hat.detach(), x_true) * batch_count
                samples_seen += batch_count
    finally:
        model.train(was_training)
    denom = max(1, samples_seen)
    init_psnr = float(init_psnr_sum / denom)
    psnr = float(psnr_sum / denom)
    return {
        "monitor_init_phase_psnr_db": init_psnr,
        "monitor_phase_psnr_db": psnr,
        "monitor_delta_psnr_db": psnr - init_psnr,
    }


def _mask_model_monitor(
    args,
    model: SingleSnapshotMaskNet,
    initializer,
    cfg: CDPConfig,
    monitor_paths: list[Path],
    cdtype,
    device,
) -> dict[str, float]:
    if not monitor_paths:
        return {}
    was_training = model.training
    model.eval()
    batch_size = max(1, int(args.train_batch_size))
    init_psnr_sum = 0.0
    psnr_sum = 0.0
    samples_seen = 0
    try:
        with torch.no_grad():
            for offset in range(0, len(monitor_paths), batch_size):
                batch_paths = monitor_paths[offset : offset + batch_size]
                x_true, _ = load_batch(batch_paths, args.image_size, cdtype, device)
                operator = model.operator()
                rng = torch.Generator(device=x_true.device) if x_true.is_cuda else torch.Generator()
                rng.manual_seed(int(args.seed) + 900_000 + offset)
                y = operator.measure(x_true, snr_db=args.train_snr_db, rng=rng).detach()
                if initializer is None:
                    x0 = model.initial_estimate(y, operator, float(args.eps))
                else:
                    x0 = initializer.build(y, operator, cfg)
                x_hat = model.reconstructor(y, operator, x0, float(args.eps))
                batch_count = int(x_true.shape[0])
                init_psnr_sum += compute_global_phase_psnr(x0.detach(), x_true) * batch_count
                psnr_sum += compute_global_phase_psnr(x_hat.detach(), x_true) * batch_count
                samples_seen += batch_count
    finally:
        model.train(was_training)
    denom = max(1, samples_seen)
    init_psnr = float(init_psnr_sum / denom)
    psnr = float(psnr_sum / denom)
    return {
        "monitor_init_phase_psnr_db": init_psnr,
        "monitor_phase_psnr_db": psnr,
        "monitor_delta_psnr_db": psnr - init_psnr,
    }


def train_fixed_operator_model(args, model: nn.Module, operator: CDPOperator, cfg: CDPConfig, dtype, cdtype, device) -> list[dict[str, float]]:
    train_paths = select_train_paths(args)
    if not train_paths:
        raise ValueError("No training samples selected.")
    print(f"[train] using {len(train_paths)} images from split={args.train_split}", flush=True)
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=float(args.train_lr), weight_decay=float(args.train_weight_decay))
    monitor_paths = train_paths[: max(1, min(len(train_paths), max(1, int(args.train_batch_size))))]
    best_epoch = 0
    best_monitor_psnr = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    model.train()
    total_epochs = int(args.train_epochs)
    batch_size = max(1, int(args.train_batch_size))
    for epoch in range(1, total_epochs + 1):
        generator = torch.Generator()
        generator.manual_seed(int(args.seed) + epoch)
        order = torch.randperm(len(train_paths), generator=generator).tolist()
        losses = []
        running_loss = 0.0
        running_psnr = 0.0
        running_init_psnr = 0.0
        samples_seen = 0
        total_batches = max(1, math.ceil(len(order) / batch_size))
        refresh_every = max(1, math.ceil(total_batches / 20))
        epoch_started = time.perf_counter()
        batch_offsets = range(0, len(order), batch_size)
        progress = progress_iter(
            batch_offsets,
            total=total_batches,
            desc=f"train epoch {epoch:03d}/{total_epochs:03d}",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
        )
        for batch_number, offset in enumerate(progress, start=1):
            batch_paths = [train_paths[index] for index in order[offset : offset + batch_size]]
            x_true, _ = load_batch(batch_paths, args.image_size, cdtype, device)
            rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
            rng.manual_seed(int(args.seed) + epoch * 1000 + offset)
            y = operator.measure(x_true, snr_db=args.snr_db, rng=rng)
            with torch.no_grad():
                x0 = initializer.build(y, operator, cfg)
            x_hat = model(y, operator, x0, float(args.eps))
            loss = phase_correlation_loss(x_hat, x_true, float(args.eps))
            if args.train_data_weight > 0.0:
                loss = loss + float(args.train_data_weight) * amplitude_data_loss(x_hat, y, operator)
            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss).item():
                _warn_skipped_batch(epoch, batch_number, "non-finite loss")
                continue
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters,
                float(args.grad_clip),
                error_if_nonfinite=False,
            )
            if not torch.isfinite(grad_norm).item():
                optimizer.zero_grad(set_to_none=True)
                _warn_skipped_batch(epoch, batch_number, "non-finite gradient norm")
                continue
            optimizer.step()
            if _has_nonfinite_parameters(model):
                raise FloatingPointError(f"Non-finite model parameter after epoch {epoch} batch {batch_number}.")
            loss_value = float(loss.detach().cpu())
            losses.append(loss_value)
            running_loss += loss_value
            batch_count = int(x_true.shape[0])
            batch_init_psnr = compute_global_phase_psnr(x0.detach(), x_true)
            batch_psnr = compute_global_phase_psnr(x_hat.detach(), x_true)
            running_init_psnr += batch_init_psnr * batch_count
            running_psnr += batch_psnr * batch_count
            samples_seen += batch_count
            if tqdm is not None:
                progress.set_postfix(
                    loss=f"{running_loss / max(1, batch_number):.4f}",
                    psnr=f"{running_psnr / max(1, samples_seen):.2f}dB",
                    init=f"{running_init_psnr / max(1, samples_seen):.2f}dB",
                )
            if batch_number < total_batches and (batch_number == 1 or batch_number % refresh_every == 0):
                _print_train_progress(
                    epoch=epoch,
                    total_epochs=total_epochs,
                    batch=batch_number,
                    total_batches=total_batches,
                    loss=running_loss / batch_number,
                    psnr=running_psnr / max(1, samples_seen),
                    batch_psnr=batch_psnr,
                    init_psnr=batch_init_psnr,
                    started_at=epoch_started,
                )
        row = {
            "epoch": float(epoch),
            "loss": float(mean(losses)) if losses else float("nan"),
            "init_phase_psnr_db": float(running_init_psnr / max(1, samples_seen)),
            "phase_psnr_db": float(running_psnr / max(1, samples_seen)),
            "runtime_sec": float(time.perf_counter() - epoch_started),
        }
        row.update(_fixed_operator_monitor(args, model, operator, initializer, cfg, monitor_paths, cdtype, device))
        monitor_psnr = float(row.get("monitor_phase_psnr_db", row["phase_psnr_db"]))
        if math.isfinite(monitor_psnr) and monitor_psnr > best_monitor_psnr:
            best_monitor_psnr = monitor_psnr
            best_epoch = epoch
            best_state = _clone_trainable_state(model)
        history.append(row)
        _print_train_progress(
            epoch=epoch,
            total_epochs=total_epochs,
            batch=total_batches,
            total_batches=total_batches,
            loss=row["loss"],
            psnr=row["phase_psnr_db"],
            init_psnr=row["init_phase_psnr_db"],
            started_at=epoch_started,
            final=True,
        )
        if "monitor_phase_psnr_db" in row:
            print(
                f"[train] epoch {epoch:03d}/{total_epochs:03d} monitor "
                f"psnr={row['monitor_phase_psnr_db']:.2f}dB "
                f"init={row['monitor_init_phase_psnr_db']:.2f}dB "
                f"delta={row['monitor_delta_psnr_db']:+.2f}dB "
                f"best_epoch={best_epoch:03d} best_psnr={best_monitor_psnr:.2f}dB",
                flush=True,
            )
    if best_state is not None:
        _restore_trainable_state(model, best_state)
        _mark_selected_epoch(history, best_epoch)
        print(
            f"[train] restored best epoch {best_epoch:03d} "
            f"by monitor_psnr={best_monitor_psnr:.2f}dB",
            flush=True,
        )
    return history


def train_mask_model(args, model: SingleSnapshotMaskNet, cfg: CDPConfig, cdtype, device) -> list[dict[str, float]]:
    train_paths = select_train_paths(args)
    if not train_paths:
        raise ValueError("No training samples selected.")
    print(f"[train] using {len(train_paths)} images from split={args.train_split}", flush=True)
    trainable_named_parameters = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    trainable_mask_names = [name for name, _ in trainable_named_parameters if "mask" in name.lower()]
    if trainable_mask_names:
        raise RuntimeError(f"B9 coded apertures must stay fixed, but these mask parameters are trainable: {trainable_mask_names}")
    print("[train] coded apertures are fixed; training only the unrolled reconstructor.", flush=True)
    trainable_parameters = [parameter for _, parameter in trainable_named_parameters]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=float(args.train_lr), weight_decay=float(args.train_weight_decay))
    initializer = INITIALIZER_REGISTRY.build(cfg.init) if int(args.init_power_iters) > 0 else None
    monitor_paths = train_paths[: max(1, min(len(train_paths), max(1, int(args.train_batch_size))))]
    best_epoch = 0
    best_monitor_psnr = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    model.train()
    total_epochs = int(args.train_epochs)
    batch_size = max(1, int(args.train_batch_size))
    for epoch in range(1, total_epochs + 1):
        generator = torch.Generator()
        generator.manual_seed(int(args.seed) + epoch)
        order = torch.randperm(len(train_paths), generator=generator).tolist()
        losses = []
        running_loss = 0.0
        running_psnr = 0.0
        running_init_psnr = 0.0
        samples_seen = 0
        total_batches = max(1, math.ceil(len(order) / batch_size))
        refresh_every = max(1, math.ceil(total_batches / 20))
        epoch_started = time.perf_counter()
        batch_offsets = range(0, len(order), batch_size)
        progress = progress_iter(
            batch_offsets,
            total=total_batches,
            desc=f"train epoch {epoch:03d}/{total_epochs:03d}",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
        )
        for batch_number, offset in enumerate(progress, start=1):
            batch_paths = [train_paths[index] for index in order[offset : offset + batch_size]]
            x_true, _ = load_batch(batch_paths, args.image_size, cdtype, device)
            operator = model.operator()
            rng = torch.Generator(device=x_true.device) if x_true.is_cuda else torch.Generator()
            rng.manual_seed(int(args.seed) + epoch * 1000 + offset)
            y = operator.measure(x_true, snr_db=args.train_snr_db, rng=rng).detach()
            with torch.no_grad():
                if initializer is None:
                    x0 = model.initial_estimate(y, operator, float(args.eps))
                else:
                    x0 = initializer.build(y, operator, cfg)
            x_hat = model.reconstructor(y, operator, x0, float(args.eps))
            loss = phase_correlation_loss(x_hat, x_true, float(args.eps))
            if args.train_data_weight > 0.0:
                loss = loss + float(args.train_data_weight) * amplitude_data_loss(x_hat, y, operator)
            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss).item():
                _warn_skipped_batch(epoch, batch_number, "non-finite loss")
                continue
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters,
                float(args.grad_clip),
                error_if_nonfinite=False,
            )
            if not torch.isfinite(grad_norm).item():
                optimizer.zero_grad(set_to_none=True)
                _warn_skipped_batch(epoch, batch_number, "non-finite gradient norm")
                continue
            optimizer.step()
            if _has_nonfinite_parameters(model):
                raise FloatingPointError(f"Non-finite model parameter after epoch {epoch} batch {batch_number}.")
            loss_value = float(loss.detach().cpu())
            losses.append(loss_value)
            running_loss += loss_value
            batch_count = int(x_true.shape[0])
            batch_init_psnr = compute_global_phase_psnr(x0.detach(), x_true)
            batch_psnr = compute_global_phase_psnr(x_hat.detach(), x_true)
            running_init_psnr += batch_init_psnr * batch_count
            running_psnr += batch_psnr * batch_count
            samples_seen += batch_count
            if tqdm is not None:
                progress.set_postfix(
                    loss=f"{running_loss / max(1, batch_number):.4f}",
                    psnr=f"{running_psnr / max(1, samples_seen):.2f}dB",
                    init=f"{running_init_psnr / max(1, samples_seen):.2f}dB",
                )
            if batch_number < total_batches and (batch_number == 1 or batch_number % refresh_every == 0):
                _print_train_progress(
                    epoch=epoch,
                    total_epochs=total_epochs,
                    batch=batch_number,
                    total_batches=total_batches,
                    loss=running_loss / batch_number,
                    psnr=running_psnr / max(1, samples_seen),
                    batch_psnr=batch_psnr,
                    init_psnr=batch_init_psnr,
                    started_at=epoch_started,
                )
        row = {
            "epoch": float(epoch),
            "loss": float(mean(losses)) if losses else float("nan"),
            "init_phase_psnr_db": float(running_init_psnr / max(1, samples_seen)),
            "phase_psnr_db": float(running_psnr / max(1, samples_seen)),
            "runtime_sec": float(time.perf_counter() - epoch_started),
        }
        row.update(_mask_model_monitor(args, model, initializer, cfg, monitor_paths, cdtype, device))
        monitor_psnr = float(row.get("monitor_phase_psnr_db", row["phase_psnr_db"]))
        if math.isfinite(monitor_psnr) and monitor_psnr > best_monitor_psnr:
            best_monitor_psnr = monitor_psnr
            best_epoch = epoch
            best_state = _clone_trainable_state(model)
        history.append(row)
        _print_train_progress(
            epoch=epoch,
            total_epochs=total_epochs,
            batch=total_batches,
            total_batches=total_batches,
            loss=row["loss"],
            psnr=row["phase_psnr_db"],
            init_psnr=row["init_phase_psnr_db"],
            started_at=epoch_started,
            final=True,
        )
        if "monitor_phase_psnr_db" in row:
            print(
                f"[train] epoch {epoch:03d}/{total_epochs:03d} monitor "
                f"psnr={row['monitor_phase_psnr_db']:.2f}dB "
                f"init={row['monitor_init_phase_psnr_db']:.2f}dB "
                f"delta={row['monitor_delta_psnr_db']:+.2f}dB "
                f"best_epoch={best_epoch:03d} best_psnr={best_monitor_psnr:.2f}dB",
                flush=True,
            )
    if best_state is not None:
        _restore_trainable_state(model, best_state)
        _mark_selected_epoch(history, best_epoch)
        print(
            f"[train] restored best epoch {best_epoch:03d} "
            f"by monitor_psnr={best_monitor_psnr:.2f}dB",
            flush=True,
        )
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
        summary[f"{name}_mean"] = float(mean(values))
        summary[f"{name}_std"] = float(pstdev(values)) if len(values) > 1 else 0.0
    return summary


def evaluate_fixed_operator_model(
    args,
    model: nn.Module,
    operator: CDPOperator,
    masks: torch.Tensor,
    cfg: CDPConfig,
    title_prefix: str,
    report_fields: dict[str, object],
    dtype,
    cdtype,
    device,
    training_history: list[dict[str, float]] | None = None,
) -> None:
    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = list_images(Path(args.data_dir).expanduser(), args.split)
    selected_paths = image_paths[args.start_index : args.start_index + args.max_samples]
    if not selected_paths:
        raise ValueError("No samples selected.")
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    rows: list[dict[str, object]] = []
    recon_dir = output_dir / "reconstructions"
    figure_dir = output_dir / "figures"
    if args.save_reconstructions:
        recon_dir.mkdir(parents=True, exist_ok=True)
    if args.save_figures:
        figure_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    batch_size = max(1, int(getattr(args, "eval_batch_size", 1)))
    batch_offsets = list(range(0, len(selected_paths), batch_size))
    eval_progress = progress_iter(
        batch_offsets,
        total=len(batch_offsets),
        desc=f"eval {report_fields['baseline_id']}",
        unit="batch",
        dynamic_ncols=True,
    )
    for offset in eval_progress:
        batch_paths = selected_paths[offset : offset + batch_size]
        sample_start = int(args.start_index) + offset
        x_true_batch, gt_gray_batch = load_phase_batch(batch_paths, args.image_size, cdtype, device)
        y_batch = observe_cdp_batch(x_true_batch, operator, args.snr_db, int(args.seed) + sample_start)
        tic = time.perf_counter()
        with torch.no_grad():
            x0_batch = initializer.build(y_batch, operator, cfg)
            x_eval_batch = model(y_batch, operator, x0_batch, float(args.eps))
        batch_runtime_sec = time.perf_counter() - tic
        last_psnr = float("nan")
        for batch_index, image_path in enumerate(batch_paths):
            sample_index = sample_start + batch_index
            x_true = x_true_batch[batch_index : batch_index + 1]
            gt_gray = gt_gray_batch[batch_index : batch_index + 1]
            y = y_batch[batch_index : batch_index + 1]
            x0 = x0_batch[batch_index : batch_index + 1]
            x_eval = x_eval_batch[batch_index : batch_index + 1]
            x_hat_aligned = align_to_ground_truth(x_eval, x_true)
            x0_aligned = align_to_ground_truth(x0, x_true)
            row = {
                "sample_index": int(sample_index),
                "image_path": image_path.as_posix(),
                "init_rel_error_phase_aligned": relative_error(x0, x_true, args.eps),
                "init_phase_psnr_db": compute_global_phase_psnr(x0, x_true),
                "init_measurement_residual": measurement_residual(x0, y, operator, args.eps),
                "rel_error_phase_aligned": relative_error(x_eval, x_true, args.eps),
                "phase_psnr_db": compute_global_phase_psnr(x_eval, x_true),
                "amplitude_error": amplitude_error(x_eval, x_true, args.eps),
                "measurement_residual": measurement_residual(x_eval, y, operator, args.eps),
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
                    title_prefix=title_prefix,
                )
            rows.append(row)
            if args.save_reconstructions:
                torch.save(
                    {
                        "x_true": x_true.detach().cpu(),
                        "x0": x0.detach().cpu(),
                        "x_hat": x_eval.detach().cpu(),
                        "x_hat_aligned": x_hat_aligned.detach().cpu(),
                        "y": y.detach().cpu(),
                        "metrics": row,
                    },
                    recon_dir / f"sample_{sample_index:06d}.pt",
                )
            last_psnr = float(row["phase_psnr_db"])
            print(f"[{report_fields['baseline_id']}] {sample_index:06d} PSNR={last_psnr:.2f}dB")
        if tqdm is not None:
            eval_progress.set_postfix(psnr=f"{last_psnr:.2f}dB")
    report = {
        **report_fields,
        "noise_model": f"snr_db={args.snr_db}",
        "config": asdict(cfg),
        "learning": {
            "train_epochs": int(args.train_epochs),
            "max_train_samples": int(args.max_train_samples),
            "effective_train_samples": len(select_train_paths(args)),
            "train_batch_size": int(args.train_batch_size),
            "train_lr": float(args.train_lr),
            "checkpoint": str(args.checkpoint),
            "history": training_history or [],
            "unrolled_denoiser": str(getattr(args, "unrolled_denoiser", "drunet")),
            "drunet_pretrained": str(getattr(args, "drunet_pretrained", "")),
            "drunet_sigma": float(getattr(args, "drunet_sigma", 0.0)),
            "drunet_domain": str(getattr(args, "drunet_domain", "")),
            "drunet_max_batch": int(getattr(args, "drunet_max_batch", 0)),
        },
        "dataset": {"path": args.data_dir, "split": args.split, "num_selected_images": len(selected_paths)},
        "mask_shape": list(masks.shape),
        "summary": summarize(rows),
        "rows": rows,
    }
    write_json(report, output_dir / "report.json")
    write_rows_csv(rows, output_dir / "per_sample.csv")
    torch.save({"masks": masks.detach().cpu(), "config": asdict(cfg)}, output_dir / "operator_masks.pt")
    print(json.dumps(report["summary"], indent=2))


def evaluate_mask_model(
    args,
    model: SingleSnapshotMaskNet,
    cfg: CDPConfig,
    title_prefix: str,
    report_fields: dict[str, object],
    cdtype,
    device,
    training_history: list[dict[str, float]] | None = None,
) -> None:
    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = list_images(Path(args.data_dir).expanduser(), args.split)
    selected_paths = image_paths[args.start_index : args.start_index + args.max_samples]
    if not selected_paths:
        raise ValueError("No samples selected.")
    rows: list[dict[str, object]] = []
    recon_dir = output_dir / "reconstructions"
    figure_dir = output_dir / "figures"
    if args.save_reconstructions:
        recon_dir.mkdir(parents=True, exist_ok=True)
    if args.save_figures:
        figure_dir.mkdir(parents=True, exist_ok=True)
    initializer = INITIALIZER_REGISTRY.build(cfg.init) if int(args.init_power_iters) > 0 else None
    model.eval()
    batch_size = max(1, int(getattr(args, "eval_batch_size", 1)))
    batch_offsets = list(range(0, len(selected_paths), batch_size))
    eval_progress = progress_iter(
        batch_offsets,
        total=len(batch_offsets),
        desc=f"eval {report_fields['baseline_id']}",
        unit="batch",
        dynamic_ncols=True,
    )
    for offset in eval_progress:
        batch_paths = selected_paths[offset : offset + batch_size]
        sample_start = int(args.start_index) + offset
        x_true_batch, gt_gray_batch = load_phase_batch(batch_paths, args.image_size, cdtype, device)
        operator = model.operator()
        y_batch = observe_cdp_batch(x_true_batch, operator, args.snr_db, int(args.seed) + sample_start)
        tic = time.perf_counter()
        with torch.no_grad():
            if initializer is None:
                x0_batch = model.initial_estimate(y_batch, operator, float(args.eps))
            else:
                x0_batch = initializer.build(y_batch, operator, cfg)
            x_eval_batch = model.reconstructor(y_batch, operator, x0_batch, float(args.eps))
        batch_runtime_sec = time.perf_counter() - tic
        last_psnr = float("nan")
        for batch_index, image_path in enumerate(batch_paths):
            sample_index = sample_start + batch_index
            x_true = x_true_batch[batch_index : batch_index + 1]
            gt_gray = gt_gray_batch[batch_index : batch_index + 1]
            y = y_batch[batch_index : batch_index + 1]
            x0 = x0_batch[batch_index : batch_index + 1]
            x_eval = x_eval_batch[batch_index : batch_index + 1]
            x_hat_aligned = align_to_ground_truth(x_eval, x_true)
            x0_aligned = align_to_ground_truth(x0, x_true)
            row = {
                "sample_index": int(sample_index),
                "image_path": image_path.as_posix(),
                "init_rel_error_phase_aligned": relative_error(x0, x_true, args.eps),
                "init_phase_psnr_db": compute_global_phase_psnr(x0, x_true),
                "init_measurement_residual": measurement_residual(x0, y, operator, args.eps),
                "rel_error_phase_aligned": relative_error(x_eval, x_true, args.eps),
                "phase_psnr_db": compute_global_phase_psnr(x_eval, x_true),
                "amplitude_error": amplitude_error(x_eval, x_true, args.eps),
                "measurement_residual": measurement_residual(x_eval, y, operator, args.eps),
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
                    title_prefix=title_prefix,
                )
            rows.append(row)
            if args.save_reconstructions:
                torch.save(
                    {
                        "x_true": x_true.detach().cpu(),
                        "x0": x0.detach().cpu(),
                        "x_hat": x_eval.detach().cpu(),
                        "x_hat_aligned": x_hat_aligned.detach().cpu(),
                        "y": y.detach().cpu(),
                        "metrics": row,
                    },
                    recon_dir / f"sample_{sample_index:06d}.pt",
                )
            last_psnr = float(row["phase_psnr_db"])
            print(f"[{report_fields['baseline_id']}] {sample_index:06d} PSNR={last_psnr:.2f}dB")
        if tqdm is not None:
            eval_progress.set_postfix(psnr=f"{last_psnr:.2f}dB")
    masks = model.phase_masks().detach()
    report = {
        **report_fields,
        "noise_model": f"snr_db={args.snr_db}",
        "config": asdict(cfg),
        "learning": {
            "train_epochs": int(args.train_epochs),
            "max_train_samples": int(args.max_train_samples),
            "effective_train_samples": len(select_train_paths(args)),
            "train_batch_size": int(args.train_batch_size),
            "train_lr": float(args.train_lr),
            "checkpoint": str(args.checkpoint),
            "learned_mask": False,
            "train_coded_apertures": False,
            "mask_design": str(getattr(args, "mask_design", "uniform_phase")),
            "history": training_history or [],
            "unrolled_denoiser": str(getattr(args, "unrolled_denoiser", "drunet")),
            "drunet_pretrained": str(getattr(args, "drunet_pretrained", "")),
            "drunet_sigma": float(getattr(args, "drunet_sigma", 0.0)),
            "drunet_domain": str(getattr(args, "drunet_domain", "")),
            "drunet_max_batch": int(getattr(args, "drunet_max_batch", 0)),
        },
        "dataset": {"path": args.data_dir, "split": args.split, "num_selected_images": len(selected_paths)},
        "mask_shape": list(masks.shape),
        "summary": summarize(rows),
        "rows": rows,
    }
    write_json(report, output_dir / "report.json")
    write_rows_csv(rows, output_dir / "per_sample.csv")
    torch.save({"masks": masks.cpu(), "config": asdict(cfg)}, output_dir / "operator_masks.pt")
    print(json.dumps(report["summary"], indent=2))


def run_fixed_operator_baseline(args, model_factory: Callable, report_fields: dict[str, object], title_prefix: str, solver: str) -> None:
    device = resolve_device(args.device)
    dtype, cdtype = get_dtypes(args.precision)
    prior_name = "frozen_pretrained_drunet" if str(args.unrolled_denoiser) == "drunet" else str(args.unrolled_denoiser)
    init_name = str(getattr(args, "init", "truncated_spectral"))
    cfg = build_config(args, device, str(report_fields["baseline_id"]), init_name, solver, prior_name)
    operator, masks = make_operator(
        args.image_size,
        args.num_masks,
        args.seed,
        dtype,
        cdtype,
        device,
        getattr(args, "mask_design", "uniform_phase"),
    )
    model = model_factory(args).to(device)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else Path(args.save_dir) / "checkpoint.pt"
    loaded = maybe_load_checkpoint(model, str(checkpoint_path), device)
    if args.eval_only and checkpoint_path.exists() and not loaded:
        raise RuntimeError(
            f"Checkpoint exists but is incompatible with the selected mask/operator: {checkpoint_path}. "
            "Use matching --mask-design/--seed/--num-masks, or retrain this baseline."
        )
    history = []
    if not args.eval_only and (not loaded or args.retrain):
        history = train_fixed_operator_model(args, model, operator, cfg, dtype, cdtype, device)
        save_checkpoint(model, checkpoint_path, {"history": history, "config": asdict(cfg)})
    evaluate_fixed_operator_model(
        args,
        model,
        operator,
        masks,
        cfg,
        title_prefix,
        report_fields,
        dtype,
        cdtype,
        device,
        training_history=history,
    )


def run_mask_baseline(args, report_fields: dict[str, object], title_prefix: str) -> None:
    device = resolve_device(args.device)
    dtype, cdtype = get_dtypes(args.precision)
    prior_name = "frozen_pretrained_drunet" if str(args.unrolled_denoiser) == "drunet" else str(args.unrolled_denoiser)
    init_name = str(getattr(args, "init", "truncated_spectral"))
    cfg = build_config(args, device, str(report_fields["baseline_id"]), init_name, "unrolled_mask_pr", prior_name)
    _, masks = make_operator(
        args.image_size,
        args.num_masks,
        args.seed,
        dtype,
        cdtype,
        device,
        getattr(args, "mask_design", "uniform_phase"),
    )
    model = SingleSnapshotMaskNet(
        image_size=args.image_size,
        dtype=dtype,
        cdtype=cdtype,
        device=device,
        num_masks=args.num_masks,
        num_layers=args.num_layers,
        seed=args.seed,
        init_step=args.init_step_size,
        channels=args.hidden_channels,
        denoiser_kind=args.unrolled_denoiser,
        drunet_pretrained=args.drunet_pretrained,
        drunet_sigma=args.drunet_sigma,
        drunet_max_batch=args.drunet_max_batch,
        drunet_domain=args.drunet_domain,
        masks=masks,
    ).to(device)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else Path(args.save_dir) / "checkpoint.pt"
    loaded = maybe_load_checkpoint(model, str(checkpoint_path), device)
    history = []
    if not args.eval_only and (not loaded or args.retrain):
        history = train_mask_model(args, model, cfg, cdtype, device)
        save_checkpoint(model, checkpoint_path, {"history": history, "config": asdict(cfg)})
    evaluate_mask_model(args, model, cfg, title_prefix, report_fields, cdtype, device, training_history=history)
