from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint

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
from baselines.unrolled_common import (  # noqa: E402
    load_batch,
    progress_iter,
    save_checkpoint,
    select_train_paths,
)
from blocks.init import bregman_spectral as _bregman_spectral  # noqa: F401,E402
from blocks.init import truncated_spectral as _truncated_spectral  # noqa: F401,E402
from blocks.init.base import INITIALIZER_REGISTRY  # noqa: E402
from blocks.likelihoods import amplitude as _amplitude  # noqa: F401,E402
from blocks.likelihoods.base import LIKELIHOOD_REGISTRY  # noqa: E402
from blocks.solvers.common import project_unit_modulus  # noqa: E402
from baselines.tfpnp_components import TFPnPResidualUNet, TFPnPResNetActorIADMM, TFPnPResNetCritic  # noqa: E402
from config.schema import CDPConfig  # noqa: E402
from core.operator_cdp import CDPOperator  # noqa: E402
from utils.common import get_dtypes  # noqa: E402
from utils.io import write_json  # noqa: E402
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr  # noqa: E402

try:  # noqa: E402
    from tqdm.auto import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "B11 tuning-free plug-and-play proximal baseline for coded diffraction phase retrieval. "
            "Uses PnP-ADMM with automatic denoising strength, penalty, and stopping decisions."
        )
    )
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "all"])
    parser.add_argument("--train-split", type=str, default="train", choices=["train", "validation", "all"])
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/B11A_tfpnp")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default=4)
    parser.add_argument("--mask-design", type=str, default="uniform_phase", choices=["gaussian", "uniform_phase", "binary_j"])
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=10000, help="Use all train images when set to 0.")
    parser.add_argument("--train-start-index", type=int, default=0)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--denoiser-micro-batch-size", type=int, default=4)
    parser.add_argument("--policy-update-batch-size", type=int, default=1)
    parser.add_argument("--denoiser-train-epochs", type=int, default=50)
    parser.add_argument("--policy-train-epochs", type=int, default=20)
    parser.add_argument("--policy-train-steps", type=int, default=800)
    parser.add_argument("--policy-warmup-steps", type=int, default=100)
    parser.add_argument("--policy-episode-train-times", type=int, default=1)
    parser.add_argument("--policy-replay-size", type=int, default=64)
    parser.add_argument("--policy-discount", type=float, default=0.99)
    parser.add_argument("--policy-target-tau", type=float, default=0.001)
    parser.add_argument("--policy-loop-penalty", type=float, default=0.05)
    parser.add_argument("--policy-entropy-weight", type=float, default=0.08)
    parser.add_argument("--checkpoint-policy-denoiser", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--critic-train-lr", type=float, default=1e-4)
    parser.add_argument("--train-lr", type=float, default=1e-4)
    parser.add_argument("--policy-train-lr", type=float, default=1e-4)
    parser.add_argument("--train-weight-decay", type=float, default=1e-5)
    parser.add_argument("--train-data-weight", type=float, default=0.02)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--denoiser-noise-min", type=float, default=1.0 / 255.0)
    parser.add_argument("--denoiser-noise-max", type=float, default=70.0 / 255.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--max-episode-steps", type=int, default=6)
    parser.add_argument("--action-pack", type=int, default=5)
    parser.add_argument("--min-iters", type=int, default=5)
    parser.add_argument("--stop-patience", type=int, default=2)
    parser.add_argument("--stop-delta", type=float, default=1e-4)
    parser.add_argument("--residual-tol", type=float, default=1e-3)
    parser.add_argument("--mu-min", type=float, default=0.08)
    parser.add_argument("--mu-max", type=float, default=0.8)
    parser.add_argument("--tau-min", type=float, default=0.05)
    parser.add_argument("--tau-max", type=float, default=0.25)
    parser.add_argument("--sigma-min", type=float, default=0.0)
    parser.add_argument("--sigma-max", type=float, default=0.06)
    parser.add_argument("--sigma-power", type=float, default=0.75)
    parser.add_argument("--denoise-mix-min", type=float, default=0.0)
    parser.add_argument("--denoise-mix-max", type=float, default=0.04)
    parser.add_argument("--policy-residual-scale", type=float, default=0.2)
    parser.add_argument(
        "--policy-mode",
        type=str,
        default="learned",
        choices=["surrogate", "learned"],
        help="surrogate is checkpoint-free; learned uses the local TFPnP ResNet actor with --policy-checkpoint.",
    )
    parser.add_argument(
        "--denoiser",
        type=str,
        default="tfpnp_unet",
        choices=["gaussian_phase", "identity", "tfpnp_unet"],
    )
    parser.add_argument("--policy-checkpoint", type=str, default="")
    parser.add_argument("--denoiser-checkpoint", type=str, default="")
    parser.add_argument("--allow-random-tfpnp-weights", action="store_true")
    parser.add_argument("--init", type=str, default="truncated_spectral", choices=["truncated_spectral", "bregman_spectral"])
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-bregman-divergence", type=str, default="l2", choices=["kl", "poisson", "itakura_saito", "l2"])
    parser.add_argument("--init-bregman-tail", type=str, default="upper", choices=["upper", "lower", "two_sided"])
    parser.add_argument("--init-bregman-keep-frac", type=float, default=0.5)
    parser.add_argument("--init-bregman-clip-quantile", type=float, default=1.0)
    parser.add_argument("--init-truncated-spectral-alpha", type=float, default=1.0)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=5)
    parser.add_argument("--init-truncated-sigma", type=float, default=1.25)
    parser.add_argument("--init-project", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--retrain-denoiser", action="store_true")
    parser.add_argument("--retrain-policy", action="store_true")
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--save-figures", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-reconstructions", action="store_true")
    return parser


def build_config(args: argparse.Namespace, device: torch.device) -> CDPConfig:
    return CDPConfig(
        init=args.init,
        solver="tfpnp_admm",
        likelihood="amplitude",
        prior=str(args.denoiser),
        image_size=args.image_size,
        num_masks=args.num_masks,
        mask_type=args.mask_design,
        max_iters=int(args.max_episode_steps) * int(args.action_pack),
        admm_rho=args.mu_min,
        init_power_iters=args.init_power_iters,
        init_bregman_divergence=args.init_bregman_divergence,
        init_bregman_tail=args.init_bregman_tail,
        init_bregman_keep_frac=args.init_bregman_keep_frac,
        init_bregman_clip_quantile=args.init_bregman_clip_quantile,
        init_truncated_spectral_alpha=args.init_truncated_spectral_alpha,
        init_truncated_kernel_size=args.init_truncated_kernel_size,
        init_truncated_sigma=args.init_truncated_sigma,
        init_project=args.init_project,
        prior_strength=args.sigma_max,
        eps=args.eps,
        snr_db=args.snr_db,
        seed=args.seed,
        precision=args.precision,
        device=str(device),
        dataset_name="faces256",
        split=args.split,
        batch_size=1,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
    )


POLICY_ARG_NAMES = [
    "max_episode_steps",
    "action_pack",
    "min_iters",
    "stop_patience",
    "stop_delta",
    "residual_tol",
    "policy_mode",
    "mu_min",
    "mu_max",
    "tau_min",
    "tau_max",
    "sigma_min",
    "sigma_max",
    "sigma_power",
    "denoise_mix_min",
    "denoise_mix_max",
    "policy_residual_scale",
    "denoiser",
    "policy_checkpoint",
    "denoiser_checkpoint",
    "allow_random_tfpnp_weights",
]


def baseline_metadata(init_name: str) -> tuple[str, str, str, str]:
    if init_name == "bregman_spectral":
        return (
            "B11.B",
            "bregman_tfpnp_pr",
            "Bregman-initialized tuning-free plug-and-play proximal baseline for noisy coded-diffraction phase retrieval.",
            "B11B Bregman TFPnP",
        )
    return (
        "B11.A",
        "tfpnp_pr",
        "Tuning-free plug-and-play proximal baseline for noisy coded-diffraction phase retrieval.",
        "B11A TFPnP",
    )


def collect_policy_args(args: argparse.Namespace) -> dict[str, object]:
    return {name: getattr(args, name) for name in POLICY_ARG_NAMES}


def checkpoint_path_for(args: argparse.Namespace) -> Path:
    return Path(args.checkpoint) if args.checkpoint else Path(args.save_dir) / "checkpoint.pt"


def policy_checkpoint_path_for(args: argparse.Namespace) -> Path:
    return Path(args.policy_checkpoint) if args.policy_checkpoint else Path(args.save_dir) / "policy.pt"


def denoiser_checkpoint_path_for(args: argparse.Namespace) -> Path:
    if args.denoiser_checkpoint:
        return Path(args.denoiser_checkpoint)
    return ROOT_DIR / "runs" / "baselines" / "B11_shared_tfpnp_denoiser" / "denoiser.pt"


def load_policy_checkpoint(args: argparse.Namespace) -> None:
    if not args.checkpoint:
        return
    checkpoint_path = checkpoint_path_for(args).expanduser()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing B11 checkpoint: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu")
    policy_args = payload.get("policy_args", {})
    for name in POLICY_ARG_NAMES:
        if name in policy_args:
            setattr(args, name, policy_args[name])


def save_policy_checkpoint(args: argparse.Namespace, cfg: CDPConfig, report: dict[str, object]) -> None:
    checkpoint_path = checkpoint_path_for(args).expanduser()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy_args": collect_policy_args(args),
            "config": asdict(cfg),
            "metadata": {
                "baseline_id": report["baseline_id"],
                "baseline_name": report["baseline_name"],
                "description": report["description"],
            },
        },
        checkpoint_path,
    )


def clamp01(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


def log_interpolate(low: float, high: float, t: float) -> float:
    low = max(float(low), 1e-12)
    high = max(float(high), low)
    return float(math.exp(math.log(low) + clamp01(t) * (math.log(high) - math.log(low))))


def amplitude_residual_value(x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, eps: float) -> float:
    pred = operator.field(x).abs()
    target = torch.sqrt(y.clamp_min(0.0) + eps)
    num = torch.linalg.norm((pred - target).reshape(y.shape[0], -1), dim=1)
    den = torch.linalg.norm(target.reshape(y.shape[0], -1), dim=1).clamp_min(eps)
    return float((num / den).mean().item())


def gaussian_phase_denoise(x: torch.Tensor, image_size: int, sigma: float, eps: float) -> torch.Tensor:
    if sigma <= 1e-6:
        return x

    batch = x.shape[0]
    dtype = x.real.dtype
    device = x.device
    sigma = float(max(sigma, 1e-6))
    max_radius = max(1, (int(image_size) - 1) // 2)
    radius = min(max_radius, max(1, int(math.ceil(3.0 * sigma))))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel_1d = torch.exp(-0.5 * (coords / sigma).square())
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(eps)
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    weight = kernel_2d.reshape(1, 1, 2 * radius + 1, 2 * radius + 1).repeat(2, 1, 1, 1)

    phase = torch.angle(x.reshape(batch, image_size, image_size))
    rep = torch.stack((torch.cos(phase), torch.sin(phase)), dim=1).to(dtype=dtype)
    rep = F.pad(rep, (radius, radius, radius, radius), mode="reflect")
    blurred = F.conv2d(rep, weight, groups=2)
    norm = torch.linalg.vector_norm(blurred, dim=1, keepdim=True).clamp_min(eps)
    blurred = blurred / norm
    x_out = torch.complex(blurred[:, 0], blurred[:, 1]).reshape(batch, -1)
    return x_out.to(dtype=x.dtype)


def _strip_checkpoint_payload(payload: object) -> dict[str, torch.Tensor]:
    if not isinstance(payload, dict):
        raise TypeError("Checkpoint payload must be a state_dict or a dict containing one.")
    for key in ("state_dict", "model", "model_state_dict", "net", "actor", "denoiser"):
        candidate = payload.get(key)
        if isinstance(candidate, dict):
            payload = candidate
            break
    state_dict = {}
    for key, value in payload.items():
        if torch.is_tensor(value):
            clean_key = str(key)
            for prefix in ("module.", "model.", "net."):
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix) :]
            state_dict[clean_key] = value
    return state_dict


def _load_module_checkpoint(module: nn.Module, checkpoint: str, device: torch.device, label: str) -> None:
    checkpoint_path = Path(checkpoint).expanduser()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing {label} checkpoint: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=device)
    state_dict = _strip_checkpoint_payload(payload)
    missing, unexpected = module.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(
            f"[B11] Loaded {label} checkpoint with strict=False "
            f"(missing={len(missing)}, unexpected={len(unexpected)})."
        )


def complex_to_image_channels(x: torch.Tensor, image_size: int) -> torch.Tensor:
    image = x.reshape(x.shape[0], image_size, image_size)
    return torch.stack((image.real, image.imag), dim=1)


def image_channels_to_complex(channels: torch.Tensor) -> torch.Tensor:
    return torch.complex(channels[:, 0], channels[:, 1]).reshape(channels.shape[0], -1)


def tfpnp_iadmm_action_range(args: argparse.Namespace) -> OrderedDict[str, dict[str, float]]:
    return OrderedDict(
        {
            "sigma_d": {
                "scale": max(float(args.sigma_max) - float(args.sigma_min), float(args.eps)),
                "shift": float(args.sigma_min),
            },
            "mu": {
                "scale": max(float(args.mu_max) - float(args.mu_min), float(args.eps)),
                "shift": float(args.mu_min),
            },
            "tau": {
                "scale": max(float(args.tau_max) - float(args.tau_min), float(args.eps)),
                "shift": float(args.tau_min),
            },
        }
    )


def build_runtime_models(args: argparse.Namespace, device: torch.device) -> tuple[nn.Module | None, nn.Module | None]:
    actor = None
    denoiser_model = None

    if args.policy_mode == "learned":
        actor = TFPnPResNetActorIADMM(
            num_inputs=11,
            action_bundle=int(args.action_pack),
            action_range=tfpnp_iadmm_action_range(args),
        ).to(device)
        actor.eval()
        policy_checkpoint = policy_checkpoint_path_for(args)
        if policy_checkpoint.exists():
            _load_module_checkpoint(actor, str(policy_checkpoint), device, "TFPnP actor")
        elif not args.allow_random_tfpnp_weights:
            raise ValueError(
                "--policy-mode learned requires a trained policy checkpoint. "
                "Use --allow-random-tfpnp-weights only for smoke tests, not paper-faithful evaluation."
            )
        else:
            print("[B11] WARNING: using randomly initialized TFPnP actor weights.")

    if args.denoiser == "tfpnp_unet":
        denoiser_model = TFPnPResidualUNet(in_channels=3, out_channels=2, requires_grad=False).to(device)
        denoiser_model.eval()
        denoiser_checkpoint = denoiser_checkpoint_path_for(args)
        if denoiser_checkpoint.exists():
            _load_module_checkpoint(denoiser_model, str(denoiser_checkpoint), device, "TFPnP denoiser")
        elif not args.allow_random_tfpnp_weights:
            raise ValueError(
                "--denoiser tfpnp_unet requires a trained denoiser checkpoint. "
                "Use gaussian_phase/identity for checkpoint-free runs."
            )
        else:
            print("[B11] WARNING: using randomly initialized TFPnP U-Net denoiser weights.")

    return actor, denoiser_model


def denoise_phase_object(
    x: torch.Tensor,
    args: argparse.Namespace,
    sigma: float | torch.Tensor,
    denoiser_model: nn.Module | None = None,
) -> torch.Tensor:
    if args.denoiser == "identity":
        return x
    if args.denoiser == "tfpnp_unet":
        if denoiser_model is None:
            raise ValueError("TFPnP U-Net denoiser was requested but no denoiser model is available.")
        image_size = int(args.image_size)
        channels = complex_to_image_channels(x, image_size)
        if torch.is_tensor(sigma):
            sigma_map = sigma.to(device=x.device, dtype=channels.dtype).view(x.shape[0], 1, 1, 1)
        else:
            sigma_map = torch.full((x.shape[0], 1, 1, 1), float(sigma), device=x.device, dtype=channels.dtype)
        sigma_map = sigma_map.expand(-1, 1, image_size, image_size)
        with torch.no_grad():
            denoised = denoiser_model(torch.cat((channels, sigma_map), dim=1))
        return image_channels_to_complex(denoised).to(dtype=x.dtype)
    return gaussian_phase_denoise(x, int(args.image_size), float(torch.as_tensor(sigma).mean().item()), float(args.eps))


def choose_policy_parameters(
    residual: float,
    residual0: float,
    decision_step: int,
    args: argparse.Namespace,
) -> dict[str, float]:
    residual_reference = max(residual0, float(args.policy_residual_scale), float(args.eps))
    residual_level = clamp01(residual / residual_reference)
    if int(args.max_episode_steps) > 1:
        time_level = 1.0 - clamp01(decision_step / float(int(args.max_episode_steps) - 1))
    else:
        time_level = 0.0
    denoise_level = clamp01(0.7 * residual_level + 0.3 * time_level)
    denoise_level = denoise_level ** max(float(args.sigma_power), 1e-6)

    sigma = float(args.sigma_min) + (float(args.sigma_max) - float(args.sigma_min)) * denoise_level
    mix = float(args.denoise_mix_min) + (float(args.denoise_mix_max) - float(args.denoise_mix_min)) * denoise_level
    mu = log_interpolate(float(args.mu_min), float(args.mu_max), 1.0 - residual_level)
    tau = log_interpolate(float(args.tau_min), float(args.tau_max), 1.0 - residual_level)
    return {"sigma": float(max(sigma, 0.0)), "mu": float(mu), "tau": float(tau), "denoise_mix": float(clamp01(mix))}


def build_tfpnp_observation(
    x: torch.Tensor,
    z: torch.Tensor,
    dual: torch.Tensor,
    y: torch.Tensor,
    operator: CDPOperator,
    decision_step: int,
    args: argparse.Namespace,
) -> torch.Tensor:
    image_size = int(args.image_size)
    state_channels = [
        complex_to_image_channels(x, image_size),
        complex_to_image_channels(z, image_size),
        complex_to_image_channels(dual, image_size),
    ]
    sqrt_y = torch.sqrt(y.clamp_min(0.0) + float(args.eps)).mean(dim=1, keepdim=True)
    sqrt_y = sqrt_y / sqrt_y.flatten(1).amax(dim=1).view(-1, 1, 1, 1).clamp_min(float(args.eps))
    mask_phase = operator.phase.squeeze(0)
    mask_cos = mask_phase.real.mean(dim=0).view(1, 1, image_size, image_size).expand(x.shape[0], -1, -1, -1)
    mask_sin = mask_phase.imag.mean(dim=0).view(1, 1, image_size, image_size).expand(x.shape[0], -1, -1, -1)
    time_value = float(decision_step) / max(1, int(args.max_episode_steps) - 1)
    time_map = torch.full_like(sqrt_y, time_value)
    sigma_n = 0.0 if args.snr_db is None else float(10.0 ** (-float(args.snr_db) / 20.0))
    sigma_map = torch.full_like(sqrt_y, sigma_n)
    return torch.cat((*state_channels, sqrt_y, mask_cos, mask_sin, time_map, sigma_map), dim=1).to(x.real.dtype)


def tfpnp_reconstruct(
    x0: torch.Tensor,
    y: torch.Tensor,
    operator: CDPOperator,
    likelihood,
    cfg: CDPConfig,
    args: argparse.Namespace,
    actor: nn.Module | None = None,
    denoiser_model: nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, object]]:
    eps = float(args.eps)
    x = project_unit_modulus(x0, eps)
    z = x.detach().clone()
    dual = torch.zeros_like(z)

    residual0 = amplitude_residual_value(x, y, operator, eps)
    residual_prev = residual0
    no_improve = 0
    iteration = 0
    trace: list[dict[str, float | int | bool]] = []
    stopped_early = False
    max_iterations = int(args.max_episode_steps) * int(args.action_pack)

    for decision_step in range(int(args.max_episode_steps)):
        before = amplitude_residual_value(x, y, operator, eps)
        policy_stop = False
        if args.policy_mode == "learned":
            if actor is None:
                raise ValueError("Learned policy mode requires an actor model.")
            state = build_tfpnp_observation(x, z, dual, y, operator, decision_step, args)
            with torch.no_grad():
                action, _, _, _ = actor(state, idx_stop=None, train=False, hidden=None)
            sigma_bundle = action["sigma_d"].clamp_min(0.0)
            mu_bundle = action["mu"].clamp_min(float(args.eps))
            tau_bundle = action["tau"].clamp_min(float(args.eps))
            policy_stop = bool((action["idx_stop"] > 0).any().item())
            sigma = float(sigma_bundle.mean().item())
            mu = float(mu_bundle.mean().item())
            tau = float(tau_bundle.mean().item())
            denoise_mix = 1.0
        else:
            policy = choose_policy_parameters(before, residual0, decision_step, args)
            sigma = float(policy["sigma"])
            mu = float(policy["mu"])
            tau = float(policy["tau"])
            denoise_mix = float(policy["denoise_mix"])
            sigma_bundle = torch.full((x.shape[0], int(args.action_pack)), sigma, device=x.device, dtype=x.real.dtype)
            mu_bundle = torch.full((x.shape[0], int(args.action_pack)), mu, device=x.device, dtype=x.real.dtype)
            tau_bundle = torch.full((x.shape[0], int(args.action_pack)), tau, device=x.device, dtype=x.real.dtype)
        trace_entry: dict[str, float | int | bool] = {
            "decision_step": int(decision_step),
            "iteration_start": int(iteration),
            "residual_before": float(before),
            "sigma": sigma,
            "mu": mu,
            "tau": tau,
            "denoise_mix": denoise_mix,
            "policy_stop": bool(policy_stop),
        }

        primal_residual = 0.0
        dual_residual = 0.0
        for inner_idx in range(int(args.action_pack)):
            sigma_i = sigma_bundle[:, inner_idx]
            mu_i = mu_bundle[:, inner_idx].view(x.shape[0], 1)
            tau_i = tau_bundle[:, inner_idx].view(x.shape[0], 1)

            x_in = z - dual
            x_prior = denoise_phase_object(x_in, args, sigma_i, denoiser_model)
            if args.policy_mode == "learned":
                x = project_unit_modulus(x_prior, eps)
            else:
                x = project_unit_modulus((1.0 - denoise_mix) * x_in + denoise_mix * x_prior, eps)

            z_prev = z
            field_z = operator.field(z)
            amp = field_z.abs().clamp_min(eps)
            target = torch.sqrt(y.clamp_min(0.0) + eps)
            gradient_field = ((amp - target) / amp).to(operator.cdtype) * field_z
            gradient = operator.field_adjoint(gradient_field)
            z = z - tau_i.to(operator.cdtype) * (gradient + mu_i.to(operator.cdtype) * (z - (x + dual)))
            z = project_unit_modulus(z, eps)
            dual = dual + x - z
            primal_residual = float(torch.linalg.norm((x - z).reshape(x.shape[0], -1), dim=1).mean().item())
            dual_residual = float(
                (mu * torch.linalg.norm((z - z_prev).reshape(x.shape[0], -1), dim=1).mean()).item()
            )
            iteration += 1

        after = amplitude_residual_value(x, y, operator, eps)
        improvement = residual_prev - after
        if iteration >= int(args.min_iters) and improvement < float(args.stop_delta):
            no_improve += 1
        else:
            no_improve = 0

        trace_entry.update(
            {
                "iteration_end": int(iteration),
                "residual_after": float(after),
                "residual_improvement": float(improvement),
                "primal_residual": float(primal_residual),
                "dual_residual": float(dual_residual),
                "no_improve_count": int(no_improve),
            }
        )
        trace.append(trace_entry)
        residual_prev = after

        if iteration >= int(args.min_iters) and (
            after <= float(args.residual_tol) or no_improve >= int(args.stop_patience) or policy_stop
        ):
            stopped_early = iteration < max_iterations
            break

    metadata = {
        "iterations": int(iteration),
        "stopped_early": bool(stopped_early),
        "residual0": float(residual0),
        "residual_final": float(residual_prev),
        "policy_trace": trace,
    }
    return x, metadata


def train_tfpnp_denoiser(
    args: argparse.Namespace,
    denoiser_model: TFPnPResidualUNet,
    cdtype: torch.dtype,
    device: torch.device,
    start_epoch: int = 1,
    history: list[dict[str, float]] | None = None,
) -> list[dict[str, float]]:
    train_paths = select_train_paths(args)
    if not train_paths:
        raise ValueError("No training samples selected for B11 denoiser.")
    print(f"[train-denoiser] using {len(train_paths)} images from split={args.train_split}", flush=True)

    for parameter in denoiser_model.parameters():
        parameter.requires_grad_(True)
    denoiser_model.train()
    optimizer = torch.optim.AdamW(
        denoiser_model.parameters(),
        lr=float(args.train_lr),
        weight_decay=float(args.train_weight_decay),
    )
    batch_size = max(1, int(args.train_batch_size))
    micro_batch_size = max(1, min(batch_size, int(args.denoiser_micro_batch_size)))
    total_epochs = int(args.denoiser_train_epochs)
    history = list(history or [])
    for epoch in range(start_epoch, total_epochs + 1):
        generator = torch.Generator()
        generator.manual_seed(int(args.seed) + epoch)
        order = torch.randperm(len(train_paths), generator=generator).tolist()
        total_batches = max(1, math.ceil(len(order) / batch_size))
        losses: list[float] = []
        progress = progress_iter(
            range(0, len(order), batch_size),
            total=total_batches,
            desc=f"denoiser {epoch:03d}/{total_epochs:03d}",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
        )
        for offset in progress:
            batch_paths = [train_paths[index] for index in order[offset : offset + batch_size]]
            x_true, _ = load_batch(batch_paths, args.image_size, cdtype, device)
            optimizer.zero_grad(set_to_none=True)
            batch_losses: list[float] = []
            for micro_start in range(0, x_true.shape[0], micro_batch_size):
                x_micro = x_true[micro_start : micro_start + micro_batch_size]
                clean = complex_to_image_channels(x_micro, int(args.image_size))
                sigma = torch.empty((clean.shape[0], 1, 1, 1), device=device, dtype=clean.dtype).uniform_(
                    float(args.denoiser_noise_min),
                    float(args.denoiser_noise_max),
                )
                noisy = clean + sigma * torch.randn_like(clean)
                sigma_map = sigma.expand(-1, 1, int(args.image_size), int(args.image_size))
                pred = denoiser_model(torch.cat((noisy, sigma_map), dim=1))
                loss = F.mse_loss(pred, clean) * (clean.shape[0] / x_true.shape[0])
                loss.backward()
                batch_losses.append(float(loss.detach().cpu()))
            torch.nn.utils.clip_grad_norm_(denoiser_model.parameters(), float(args.grad_clip), error_if_nonfinite=False)
            optimizer.step()
            loss_value = float(sum(batch_losses))
            losses.append(loss_value)
            if tqdm is not None:
                progress.set_postfix(loss=f"{mean(losses):.6f}")
        row = {"epoch": float(epoch), "denoiser_loss": float(mean(losses)) if losses else float("nan")}
        history.append(row)
        print(f"[train-denoiser] epoch {epoch:03d}/{total_epochs:03d} loss={row['denoiser_loss']:.6f}", flush=True)

    for parameter in denoiser_model.parameters():
        parameter.requires_grad_(False)
    denoiser_model.eval()
    return history


def phase_psnr_reward(x_hat: torch.Tensor, x_true: torch.Tensor, eps: float) -> torch.Tensor:
    del eps
    phase_hat = torch.angle(x_hat.reshape(x_hat.shape[0], -1))
    phase_true = torch.angle(x_true.reshape(x_true.shape[0], -1))
    diff = torch.atan2(torch.sin(phase_hat - phase_true), torch.cos(phase_hat - phase_true))
    mse = diff.square().mean(dim=1).clamp_min(1e-12)
    return (10.0 * torch.log10((math.pi * math.pi) / mse)).view(-1, 1)


def denoiser_forward_memory_safe(
    denoiser_model: TFPnPResidualUNet,
    denoiser_input: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    if torch.is_grad_enabled() and bool(args.checkpoint_policy_denoiser):
        return activation_checkpoint(denoiser_model, denoiser_input, use_reentrant=False)
    return denoiser_model(denoiser_input)


def tfpnp_solver_transition(
    x: torch.Tensor,
    z: torch.Tensor,
    dual: torch.Tensor,
    y: torch.Tensor,
    operator: CDPOperator,
    args: argparse.Namespace,
    action: dict[str, torch.Tensor],
    denoiser_model: TFPnPResidualUNet,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    eps = float(args.eps)
    sigma_bundle = action["sigma_d"].clamp_min(0.0)
    mu_bundle = action["mu"].clamp_min(float(args.eps))
    tau_bundle = action["tau"].clamp_min(float(args.eps))
    for inner_idx in range(int(args.action_pack)):
        sigma_i = sigma_bundle[:, inner_idx]
        mu_i = mu_bundle[:, inner_idx].view(x.shape[0], 1)
        tau_i = tau_bundle[:, inner_idx].view(x.shape[0], 1)

        x_in = z - dual
        image_size = int(args.image_size)
        channels = complex_to_image_channels(x_in, image_size)
        sigma_map = sigma_i.to(device=x.device, dtype=channels.dtype).view(x.shape[0], 1, 1, 1)
        sigma_map = sigma_map.expand(-1, 1, image_size, image_size)
        denoiser_input = torch.cat((channels, sigma_map), dim=1)
        x_prior = image_channels_to_complex(denoiser_forward_memory_safe(denoiser_model, denoiser_input, args)).to(
            dtype=x.dtype
        )
        x = project_unit_modulus(x_prior, eps)

        field_z = operator.field(z)
        amp = field_z.abs().clamp_min(eps)
        target = torch.sqrt(y.clamp_min(0.0) + eps)
        gradient_field = ((amp - target) / amp).to(operator.cdtype) * field_z
        gradient = operator.field_adjoint(gradient_field)
        z = z - tau_i.to(operator.cdtype) * (gradient + mu_i.to(operator.cdtype) * (z - (x + dual)))
        z = project_unit_modulus(z, eps)
        dual = dual + x - z
    return x, z, dual


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.mul_(1.0 - float(tau)).add_(source_param, alpha=float(tau))


def hard_update(target: nn.Module, source: nn.Module) -> None:
    target.load_state_dict(source.state_dict())


TRAINING_ARG_NAMES = [
    "max_train_samples",
    "train_start_index",
    "train_batch_size",
    "denoiser_micro_batch_size",
    "policy_update_batch_size",
    "denoiser_train_epochs",
    "policy_train_steps",
    "policy_warmup_steps",
    "policy_episode_train_times",
    "policy_replay_size",
    "max_episode_steps",
    "action_pack",
    "image_size",
    "num_masks",
    "mask_design",
    "snr_db",
    "sigma_min",
    "sigma_max",
    "mu_min",
    "mu_max",
    "tau_min",
    "tau_max",
    "seed",
    "init",
]

DENOISER_ARG_NAMES = [
    "max_train_samples",
    "train_start_index",
    "train_batch_size",
    "denoiser_micro_batch_size",
    "denoiser_train_epochs",
    "image_size",
    "denoiser_noise_min",
    "denoiser_noise_max",
    "seed",
    "precision",
    "data_dir",
    "train_split",
]


def collect_training_args(args: argparse.Namespace) -> dict[str, object]:
    return {name: getattr(args, name) for name in TRAINING_ARG_NAMES}


def collect_denoiser_args(args: argparse.Namespace) -> dict[str, object]:
    return {name: getattr(args, name) for name in DENOISER_ARG_NAMES}


def checkpoint_metadata_args(path: Path, key: str) -> dict[str, object] | None:
    if not path.exists():
        return None
    payload = torch.load(path, map_location="cpu")
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    training_args = metadata.get(key, {}) if isinstance(metadata, dict) else {}
    return dict(training_args) if isinstance(training_args, dict) and training_args else None


def checkpoint_training_args(path: Path) -> dict[str, object] | None:
    return checkpoint_metadata_args(path, "training_args")


def checkpoint_denoiser_args(path: Path) -> dict[str, object] | None:
    return checkpoint_metadata_args(path, "denoiser_args")


def checkpoint_args_match(expected: dict[str, object], actual: dict[str, object] | None, path: Path, label: str) -> bool:
    if actual is None:
        print(f"[train] {label} checkpoint {path} has no compatible metadata; retraining.", flush=True)
        return False
    mismatches = [name for name, value in expected.items() if actual.get(name) != value]
    if mismatches:
        preview = ", ".join(mismatches[:5])
        print(f"[train] {label} checkpoint {path} was trained with different args ({preview}); retraining.", flush=True)
        return False
    return True


def checkpoints_match_training_args(args: argparse.Namespace, paths: list[Path]) -> bool:
    expected = collect_training_args(args)
    for path in paths:
        if not checkpoint_args_match(expected, checkpoint_training_args(path), path, "policy"):
            return False
    return True


def checkpoint_matches_denoiser_args(args: argparse.Namespace, path: Path) -> bool:
    return checkpoint_args_match(collect_denoiser_args(args), checkpoint_denoiser_args(path), path, "denoiser")


def denoiser_checkpoint_can_extend(args: argparse.Namespace, path: Path) -> tuple[bool, int, list[dict[str, float]]]:
    actual = checkpoint_denoiser_args(path)
    if actual is None:
        return False, 0, []
    expected = collect_denoiser_args(args)
    comparable = [name for name in DENOISER_ARG_NAMES if name != "denoiser_train_epochs"]
    mismatches = [name for name in comparable if actual.get(name) != expected.get(name)]
    if mismatches:
        return False, 0, []
    completed_epochs = int(actual.get("denoiser_train_epochs", 0) or 0)
    target_epochs = int(args.denoiser_train_epochs)
    if completed_epochs <= 0 or completed_epochs >= target_epochs:
        return False, completed_epochs, []
    payload = torch.load(path, map_location="cpu")
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    history = metadata.get("history", []) if isinstance(metadata, dict) else []
    if not isinstance(history, list):
        history = []
    print(
        f"[train-denoiser] extending {path} from {completed_epochs} to {target_epochs} epochs.",
        flush=True,
    )
    return True, completed_epochs, [dict(row) for row in history if isinstance(row, dict)]


def cli_arg_was_provided(name: str) -> bool:
    option = f"--{name.replace('_', '-')}"
    no_option = f"--no-{name.replace('_', '-')}"
    return any(arg == option or arg.startswith(f"{option}=") or arg == no_option for arg in sys.argv[1:])


def apply_learned_checkpoint_training_args(args: argparse.Namespace) -> None:
    if args.policy_mode != "learned" or args.retrain or args.retrain_policy:
        return
    policy_path = policy_checkpoint_path_for(args)
    if not policy_path.exists():
        return
    training_args = checkpoint_training_args(policy_path)
    if training_args is None:
        if args.eval_only:
            raise ValueError(
                f"Policy checkpoint {policy_path} has no training_args metadata. "
                "Pass the original sigma/mu/tau ranges explicitly or retrain the policy."
            )
        return
    for name in TRAINING_ARG_NAMES:
        if name in training_args and not cli_arg_was_provided(name):
            setattr(args, name, training_args[name])
    print(f"[checkpoint] using learned-policy training args from {policy_path}", flush=True)


def train_tfpnp_actor(
    args: argparse.Namespace,
    actor: TFPnPResNetActorIADMM,
    denoiser_model: TFPnPResidualUNet,
    operator: CDPOperator,
    cfg: CDPConfig,
    cdtype: torch.dtype,
    device: torch.device,
) -> list[dict[str, float]]:
    train_paths = select_train_paths(args)
    if not train_paths:
        raise ValueError("No training samples selected for B11 actor.")
    print(f"[train-policy] using {len(train_paths)} images from split={args.train_split} with MDDPG", flush=True)
    for parameter in denoiser_model.parameters():
        parameter.requires_grad_(False)
    denoiser_model.eval()

    actor.train()
    critic = TFPnPResNetCritic(num_inputs=11).to(device)
    critic_target = TFPnPResNetCritic(num_inputs=11).to(device)
    hard_update(critic_target, critic)
    optimizer_actor = torch.optim.Adam(actor.parameters(), lr=float(args.policy_train_lr))
    optimizer_critic = torch.optim.Adam(critic.parameters(), lr=float(args.critic_train_lr))
    value_criterion = nn.MSELoss()
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    collect_batch_size = max(1, int(args.train_batch_size))
    update_batch_size = max(1, min(collect_batch_size, int(args.policy_update_batch_size)))
    total_steps = int(args.policy_train_steps)
    if total_steps <= int(args.policy_warmup_steps):
        raise ValueError(
            "B11 policy MDDPG needs --policy-train-steps greater than --policy-warmup-steps. "
            f"Got policy_train_steps={total_steps} and policy_warmup_steps={int(args.policy_warmup_steps)}."
        )
    replay_capacity = max(update_batch_size, int(args.policy_replay_size))
    replay: list[dict[str, torch.Tensor | int]] = []
    history: list[dict[str, float]] = []
    progress = progress_iter(range(1, total_steps + 1), total=total_steps, desc="policy MDDPG", unit="step")
    for step in progress:
        offset = ((step - 1) * collect_batch_size) % len(train_paths)
        if offset + collect_batch_size <= len(train_paths):
            batch_paths = train_paths[offset : offset + collect_batch_size]
        else:
            wrap = (offset + collect_batch_size) - len(train_paths)
            batch_paths = train_paths[offset:] + train_paths[:wrap]
        x_true, _ = load_batch(batch_paths, args.image_size, cdtype, device)
        rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
        rng.manual_seed(int(args.seed) + step)
        y = operator.measure(x_true, snr_db=args.snr_db, rng=rng)
        with torch.no_grad():
            x = project_unit_modulus(initializer.build(y, operator, cfg), float(args.eps))
            z = x.detach().clone()
            dual = torch.zeros_like(z)
            actor.eval()
            for decision_step in range(int(args.max_episode_steps)):
                replay.append(
                    {
                        "x": x.detach().cpu(),
                        "z": z.detach().cpu(),
                        "dual": dual.detach().cpu(),
                        "y": y.detach().cpu(),
                        "x_true": x_true.detach().cpu(),
                        "decision_step": int(decision_step),
                    }
                )
                if len(replay) > replay_capacity:
                    replay = replay[-replay_capacity:]
                state = build_tfpnp_observation(x, z, dual, y, operator, decision_step, args)
                action, _, _, _ = actor(state, idx_stop=None, train=True, hidden=None)
                x, z, dual = tfpnp_solver_transition(x, z, dual, y, operator, args, action, denoiser_model)
                if bool((action["idx_stop"] > 0).all().item()):
                    break

        if step <= int(args.policy_warmup_steps) or not replay:
            continue

        q_total = 0.0
        critic_total = 0.0
        entropy_total = 0.0
        updates = max(1, int(args.policy_episode_train_times))
        for _ in range(updates):
            samples = random.sample(replay, min(update_batch_size, len(replay)))
            x = torch.cat([sample["x"] for sample in samples], dim=0).to(device=device, dtype=operator.cdtype)
            z = torch.cat([sample["z"] for sample in samples], dim=0).to(device=device, dtype=operator.cdtype)
            dual = torch.cat([sample["dual"] for sample in samples], dim=0).to(device=device, dtype=operator.cdtype)
            y_batch = torch.cat([sample["y"] for sample in samples], dim=0).to(device=device, dtype=operator.dtype)
            x_true_batch = torch.cat([sample["x_true"] for sample in samples], dim=0).to(device=device, dtype=operator.cdtype)
            decision_steps = [int(sample["decision_step"]) for sample in samples]
            decision_step = int(round(sum(decision_steps) / max(1, len(decision_steps))))

            actor.train(x.shape[0] > 1)
            critic.train()
            state = build_tfpnp_observation(x, z, dual, y_batch, operator, decision_step, args)
            action, action_log_prob, dist_entropy, _ = actor(state, idx_stop=None, train=True, hidden=None)
            x2, z2, dual2 = tfpnp_solver_transition(x, z, dual, y_batch, operator, args, action, denoiser_model)
            next_state = build_tfpnp_observation(
                x2,
                z2,
                dual2,
                y_batch,
                operator,
                min(decision_step + 1, int(args.max_episode_steps) - 1),
                args,
            )
            reward = phase_psnr_reward(x2, x_true_batch, float(args.eps)) - phase_psnr_reward(
                x, x_true_batch, float(args.eps)
            )
            reward = reward - float(args.policy_loop_penalty)

            value_current = critic(state)
            with torch.no_grad():
                stop = action["idx_stop"].float().view(-1, 1)
                value_next_target = float(args.policy_discount) * (1.0 - stop) * critic_target(next_state)
                q_target = reward + value_next_target
            advantage = (q_target - value_current).detach()
            a2c_loss = action_log_prob * advantage
            value_next = float(args.policy_discount) * (1.0 - action["idx_stop"].float().view(-1, 1)) * critic(next_state)
            ddpg_loss = value_next + reward
            policy_loss = -(a2c_loss + ddpg_loss + float(args.policy_entropy_weight) * dist_entropy).mean()
            value_loss = value_criterion(q_target, value_current)

            optimizer_actor.zero_grad(set_to_none=True)
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 50.0)
            optimizer_actor.step()

            optimizer_critic.zero_grad(set_to_none=True)
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 50.0)
            optimizer_critic.step()
            soft_update(critic_target, critic, float(args.policy_target_tau))

            q_total += float((-policy_loss).detach().cpu())
            critic_total += float(value_loss.detach().cpu())
            entropy_total += float(dist_entropy.mean().detach().cpu())

        row = {
            "step": float(step),
            "replay_size": float(len(replay)),
            "Q": q_total / updates,
            "critic_loss": critic_total / updates,
            "dist_entropy": entropy_total / updates,
        }
        history.append(row)
        if tqdm is not None:
            progress.set_postfix(Q=f"{row['Q']:.3f}", closs=f"{row['critic_loss']:.3f}", rpm=len(replay))
        if step == total_steps or step % max(1, total_steps // 20) == 0:
            print(
                f"[train-policy] step {step:05d}/{total_steps:05d} "
                f"Q={row['Q']:.4f} closs={row['critic_loss']:.4f} "
                f"entropy={row['dist_entropy']:.4f} rpm={len(replay)}",
                flush=True,
            )
    actor.eval()
    return history


def maybe_train_tfpnp_models(
    args: argparse.Namespace,
    cfg: CDPConfig,
    operator: CDPOperator,
    cdtype: torch.dtype,
    device: torch.device,
) -> dict[str, object]:
    if args.policy_mode != "learned" or args.denoiser != "tfpnp_unet":
        return {"trained": False, "reason": "policy_mode/denoiser do not require learned TFPnP checkpoints"}
    policy_path = policy_checkpoint_path_for(args)
    denoiser_path = denoiser_checkpoint_path_for(args)
    if args.eval_only:
        return {"trained": False, "reason": "eval_only"}
    denoiser_compatible = denoiser_path.exists() and checkpoint_matches_denoiser_args(args, denoiser_path)
    can_extend_denoiser, completed_denoiser_epochs, existing_denoiser_history = (
        denoiser_checkpoint_can_extend(args, denoiser_path) if denoiser_path.exists() else (False, 0, [])
    )
    policy_compatible = policy_path.exists() and checkpoints_match_training_args(args, [policy_path])
    if denoiser_compatible and policy_compatible and not args.retrain and not args.retrain_denoiser and not args.retrain_policy:
        return {"trained": False, "reason": "existing checkpoints reused"}

    denoiser_model = TFPnPResidualUNet(in_channels=3, out_channels=2, requires_grad=True).to(device)
    denoiser_changed = False
    if denoiser_compatible and not args.retrain and not args.retrain_denoiser:
        _load_module_checkpoint(denoiser_model, str(denoiser_path), device, "TFPnP denoiser")
        denoiser_history: list[dict[str, float]] = []
    elif can_extend_denoiser and not args.retrain and not args.retrain_denoiser:
        _load_module_checkpoint(denoiser_model, str(denoiser_path), device, "TFPnP denoiser")
        denoiser_history = train_tfpnp_denoiser(
            args,
            denoiser_model,
            cdtype,
            device,
            start_epoch=completed_denoiser_epochs + 1,
            history=existing_denoiser_history,
        )
        denoiser_changed = True
        save_checkpoint(
            denoiser_model,
            denoiser_path,
            {
                "history": denoiser_history,
                "stage": "denoiser",
                "config": asdict(cfg),
                "denoiser_args": collect_denoiser_args(args),
            },
        )
    else:
        denoiser_history = train_tfpnp_denoiser(args, denoiser_model, cdtype, device)
        denoiser_changed = True
        save_checkpoint(
            denoiser_model,
            denoiser_path,
            {
                "history": denoiser_history,
                "stage": "denoiser",
                "config": asdict(cfg),
                "denoiser_args": collect_denoiser_args(args),
            },
        )

    actor = TFPnPResNetActorIADMM(
        num_inputs=11,
        action_bundle=int(args.action_pack),
        action_range=tfpnp_iadmm_action_range(args),
    ).to(device)
    if policy_compatible and not denoiser_changed and not args.retrain and not args.retrain_policy and not args.retrain_denoiser:
        _load_module_checkpoint(actor, str(policy_path), device, "TFPnP actor")
        policy_history: list[dict[str, float]] = []
    else:
        policy_history = train_tfpnp_actor(args, actor, denoiser_model, operator, cfg, cdtype, device)
        save_checkpoint(
            actor,
            policy_path,
            {
                "history": policy_history,
                "stage": "policy",
                "config": asdict(cfg),
                "training_args": collect_training_args(args),
            },
        )
    return {
        "trained": True,
        "policy_checkpoint": policy_path.as_posix(),
        "denoiser_checkpoint": denoiser_path.as_posix(),
        "denoiser_history": denoiser_history,
        "policy_history": policy_history,
    }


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
        "policy_steps",
        "stopped_early",
        "final_sigma",
        "final_mu",
        "final_tau",
        "final_denoise_mix",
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
        "iterations",
    ]
    summary: dict[str, object] = {"num_samples": len(rows)}
    for name in metric_names:
        values = [float(row[name]) for row in rows]
        summary[f"{name}_mean"] = float(mean(values))
        summary[f"{name}_std"] = float(pstdev(values)) if len(values) > 1 else 0.0
    summary["stopped_early_count"] = int(sum(1 for row in rows if bool(row.get("stopped_early", False))))
    return summary


def report_config(args: argparse.Namespace, cfg: CDPConfig) -> dict[str, object]:
    config = asdict(cfg)
    config.update(
        {
            "max_episode_steps": int(args.max_episode_steps),
            "action_pack": int(args.action_pack),
            "policy_variant": "resnet_iadmm_actor" if args.policy_mode == "learned" else "residual_driven_surrogate",
            "policy_mode": str(args.policy_mode),
            "denoiser": str(args.denoiser),
            "policy_checkpoint": policy_checkpoint_path_for(args).as_posix(),
            "denoiser_checkpoint": denoiser_checkpoint_path_for(args).as_posix(),
            "max_train_samples": int(args.max_train_samples),
            "train_split": str(args.train_split),
            "train_start_index": int(args.train_start_index),
            "train_batch_size": int(args.train_batch_size),
            "denoiser_micro_batch_size": int(args.denoiser_micro_batch_size),
            "policy_update_batch_size": int(args.policy_update_batch_size),
            "checkpoint_policy_denoiser": bool(args.checkpoint_policy_denoiser),
            "denoiser_train_epochs": int(args.denoiser_train_epochs),
            "retrain_denoiser": bool(args.retrain_denoiser),
            "retrain_policy": bool(args.retrain_policy),
            "policy_train_steps": int(args.policy_train_steps),
            "policy_warmup_steps": int(args.policy_warmup_steps),
            "policy_episode_train_times": int(args.policy_episode_train_times),
            "policy_replay_size": int(args.policy_replay_size),
            "policy_discount": float(args.policy_discount),
            "policy_target_tau": float(args.policy_target_tau),
            "policy_loop_penalty": float(args.policy_loop_penalty),
            "policy_entropy_weight": float(args.policy_entropy_weight),
            "train_lr": float(args.train_lr),
            "policy_train_lr": float(args.policy_train_lr),
            "critic_train_lr": float(args.critic_train_lr),
            "train_weight_decay": float(args.train_weight_decay),
            "train_data_weight": float(args.train_data_weight),
            "denoiser_noise_min": float(args.denoiser_noise_min),
            "denoiser_noise_max": float(args.denoiser_noise_max),
            "mu_min": float(args.mu_min),
            "mu_max": float(args.mu_max),
            "tau_min": float(args.tau_min),
            "tau_max": float(args.tau_max),
            "sigma_min": float(args.sigma_min),
            "sigma_max": float(args.sigma_max),
            "sigma_power": float(args.sigma_power),
            "policy_residual_scale": float(args.policy_residual_scale),
            "denoise_mix_min": float(args.denoise_mix_min),
            "denoise_mix_max": float(args.denoise_mix_max),
            "min_iters": int(args.min_iters),
            "stop_patience": int(args.stop_patience),
            "stop_delta": float(args.stop_delta),
            "residual_tol": float(args.residual_tol),
        }
    )
    return config


def main() -> None:
    args = build_parser().parse_args()
    load_policy_checkpoint(args)
    apply_learned_checkpoint_training_args(args)
    device = resolve_device(args.device)
    dtype, cdtype = get_dtypes(args.precision)
    cfg = build_config(args, device)
    baseline_id, baseline_name, description, title_prefix = baseline_metadata(cfg.init)

    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list_images(Path(args.data_dir).expanduser(), args.split)
    selected_paths = image_paths[args.start_index : args.start_index + args.max_samples]
    if not selected_paths:
        raise ValueError("No samples selected.")

    operator, masks = make_operator(args.image_size, args.num_masks, args.seed, dtype, cdtype, device, args.mask_design)
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    likelihood = LIKELIHOOD_REGISTRY.build("amplitude")
    training_report = maybe_train_tfpnp_models(args, cfg, operator, cdtype, device)
    actor, denoiser_model = build_runtime_models(args, device)

    rows: list[dict[str, object]] = []
    recon_dir = output_dir / "reconstructions"
    figure_dir = output_dir / "figures"
    if args.save_reconstructions:
        recon_dir.mkdir(parents=True, exist_ok=True)
    if args.save_figures:
        figure_dir.mkdir(parents=True, exist_ok=True)

    iterator = enumerate(selected_paths, start=args.start_index)
    if tqdm is not None:
        iterator = tqdm(iterator, total=len(selected_paths), desc=baseline_id, unit="img")

    for sample_index, image_path in iterator:
        x_true, gt_gray = load_phase_object(image_path, args.image_size, cdtype, device)
        y = observe_cdp(x_true, operator, args.snr_db, args.seed + sample_index)

        tic = time.perf_counter()
        x0 = initializer.build(y, operator, cfg)
        x_hat, metadata = tfpnp_reconstruct(x0, y, operator, likelihood, cfg, args, actor, denoiser_model)
        runtime_sec = time.perf_counter() - tic

        x0_aligned = align_to_ground_truth(x0, x_true)
        x_hat_aligned = align_to_ground_truth(x_hat, x_true)
        trace = metadata["policy_trace"]
        last_action = trace[-1] if trace else {}
        row = {
            "sample_index": int(sample_index),
            "image_path": image_path.as_posix(),
            "init_rel_error_phase_aligned": relative_error(x0_aligned, x_true, args.eps),
            "init_phase_psnr_db": compute_global_phase_psnr(x0, x_true),
            "init_measurement_residual": measurement_residual(x0, y, operator, args.eps),
            "rel_error_phase_aligned": relative_error(x_hat_aligned, x_true, args.eps),
            "phase_psnr_db": compute_global_phase_psnr(x_hat, x_true),
            "amplitude_error": amplitude_error(x_hat, x_true, args.eps),
            "measurement_residual": measurement_residual(x_hat, y, operator, args.eps),
            "runtime_sec": float(runtime_sec),
            "iterations": int(metadata["iterations"]),
            "policy_steps": int(len(trace)),
            "stopped_early": bool(metadata["stopped_early"]),
            "residual0": float(metadata["residual0"]),
            "residual_final": float(metadata["residual_final"]),
            "final_sigma": float(last_action.get("sigma", 0.0)),
            "final_mu": float(last_action.get("mu", 0.0)),
            "final_tau": float(last_action.get("tau", 0.0)),
            "final_denoise_mix": float(last_action.get("denoise_mix", 0.0)),
            "policy_trace": trace,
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
                {"x_true": x_true.cpu(), "x0": x0.cpu(), "x_hat": x_hat.cpu(), "y": y.cpu(), "metrics": row},
                recon_dir / f"sample_{sample_index:06d}.pt",
            )
        print(
            f"[{baseline_id}] {sample_index:06d} PSNR={row['phase_psnr_db']:.2f}dB "
            f"iters={row['iterations']} sigma={row['final_sigma']:.3f} "
            f"mu={row['final_mu']:.3f} tau={row['final_tau']:.3f}"
        )

    report = {
        "baseline_id": baseline_id,
        "baseline_name": baseline_name,
        "description": description,
        "noise_model": f"snr_db={args.snr_db}",
        "pipeline": {
            "init": cfg.init,
            "solver": "inexact_pnp_admm",
            "likelihood": "amplitude",
            "prior": str(args.denoiser),
            "policy": "resnet_iadmm_actor" if args.policy_mode == "learned" else "residual_driven_surrogate",
            "paper_alignment": (
                "Uses the PR-specific inexact PnP-ADMM update from the official TFPnP code and "
                "ships local implementations of the paper's residual U-Net denoiser, ResNet "
                "IADMM actor, weight-normalized critic, replay memory training loop, A2C stopping "
                "loss, and DDPG continuous-action loss. The intended fair mode trains the denoiser "
                "supervised and trains the actor with MDDPG on this benchmark's FFHQ-CDP data."
            ),
        },
        "paper_reference": {
            "title": "Tuning-free Plug-and-Play Proximal Algorithm for Inverse Imaging Problems",
            "authors": "Kaixuan Wei, Angelica Aviles-Rivero, Jingwei Liang, Ying Fu, Carola-Bibiane Schonlieb, Hua Huang",
            "venue": "ICML 2020",
            "url": "https://proceedings.mlr.press/v119/wei20b.html",
            "official_code": "https://github.com/Vandermode/TFPnP",
        },
        "config": report_config(args, cfg),
        "training": training_report,
        "dataset": {"path": args.data_dir, "split": args.split, "num_selected_images": len(selected_paths)},
        "mask_shape": list(masks.shape),
        "summary": summarize(rows),
        "rows": rows,
    }
    write_json(report, output_dir / "report.json")
    write_rows_csv(rows, output_dir / "per_sample.csv")
    torch.save({"masks": masks.cpu(), "config": report["config"]}, output_dir / "operator_masks.pt")
    if not args.eval_only or not args.checkpoint:
        save_policy_checkpoint(args, cfg, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
