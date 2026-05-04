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
from blocks.init import bregman_spectral as _bregman_spectral  # noqa: F401,E402
from blocks.init import truncated_spectral as _truncated_spectral  # noqa: F401,E402
from blocks.init.base import INITIALIZER_REGISTRY  # noqa: E402
from blocks.likelihoods import amplitude as _amplitude  # noqa: F401,E402
from blocks.likelihoods.base import LIKELIHOOD_REGISTRY  # noqa: E402
from blocks.solvers.common import project_unit_modulus  # noqa: E402
from config.schema import CDPConfig  # noqa: E402
from core.operator_cdp import CDPOperator  # noqa: E402
from utils.common import get_dtypes  # noqa: E402
from utils.io import write_json  # noqa: E402
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "B11 tuning-free plug-and-play proximal baseline for coded diffraction phase retrieval. "
            "Uses PnP-ADMM with automatic denoising strength, penalty, and stopping decisions."
        )
    )
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "all"])
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/B11A_tfpnp")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default=4)
    parser.add_argument("--mask-design", type=str, default="uniform_phase", choices=["gaussian", "uniform_phase", "binary_j"])
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--max-episode-steps", type=int, default=2)
    parser.add_argument("--action-pack", type=int, default=5)
    parser.add_argument("--min-iters", type=int, default=5)
    parser.add_argument("--stop-patience", type=int, default=2)
    parser.add_argument("--stop-delta", type=float, default=1e-4)
    parser.add_argument("--residual-tol", type=float, default=1e-3)
    parser.add_argument("--mu-min", type=float, default=0.08)
    parser.add_argument("--mu-max", type=float, default=2.0)
    parser.add_argument("--sigma-min", type=float, default=0.0)
    parser.add_argument("--sigma-max", type=float, default=0.25)
    parser.add_argument("--sigma-power", type=float, default=0.75)
    parser.add_argument("--denoise-mix-min", type=float, default=0.0)
    parser.add_argument("--denoise-mix-max", type=float, default=0.04)
    parser.add_argument("--policy-residual-scale", type=float, default=0.2)
    parser.add_argument("--denoiser", type=str, default="gaussian_phase", choices=["gaussian_phase", "identity"])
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
    "mu_min",
    "mu_max",
    "sigma_min",
    "sigma_max",
    "sigma_power",
    "denoise_mix_min",
    "denoise_mix_max",
    "policy_residual_scale",
    "denoiser",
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


def denoise_phase_object(x: torch.Tensor, args: argparse.Namespace, sigma: float) -> torch.Tensor:
    if args.denoiser == "identity":
        return x
    return gaussian_phase_denoise(x, int(args.image_size), sigma, float(args.eps))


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
    return {"sigma": float(max(sigma, 0.0)), "mu": float(mu), "denoise_mix": float(clamp01(mix))}


def tfpnp_reconstruct(
    x0: torch.Tensor,
    y: torch.Tensor,
    operator: CDPOperator,
    likelihood,
    cfg: CDPConfig,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, object]]:
    eps = float(args.eps)
    x = project_unit_modulus(x0, eps)
    z = operator.field(x).detach().clone()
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
        policy = choose_policy_parameters(before, residual0, decision_step, args)
        sigma = float(policy["sigma"])
        mu = float(policy["mu"])
        denoise_mix = float(policy["denoise_mix"])
        trace_entry: dict[str, float | int | bool] = {
            "decision_step": int(decision_step),
            "iteration_start": int(iteration),
            "residual_before": float(before),
            "sigma": sigma,
            "mu": mu,
            "denoise_mix": denoise_mix,
        }

        primal_residual = 0.0
        dual_residual = 0.0
        for _ in range(int(args.action_pack)):
            x_in = project_unit_modulus(operator.field_adjoint(z - dual), eps)
            x_prior = denoise_phase_object(x_in, args, sigma)
            x = project_unit_modulus((1.0 - denoise_mix) * x_in + denoise_mix * x_prior, eps)
            field_x = operator.field(x)
            z_prev = z
            z = likelihood.prox_field(field_x + dual, y, mu, cfg)
            dual = dual + field_x - z
            primal_residual = float(torch.linalg.norm((field_x - z).reshape(x.shape[0], -1), dim=1).mean().item())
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
            after <= float(args.residual_tol) or no_improve >= int(args.stop_patience)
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
            "policy_variant": "residual_driven_surrogate",
            "denoiser": str(args.denoiser),
            "mu_min": float(args.mu_min),
            "mu_max": float(args.mu_max),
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

    rows: list[dict[str, object]] = []
    recon_dir = output_dir / "reconstructions"
    figure_dir = output_dir / "figures"
    if args.save_reconstructions:
        recon_dir.mkdir(parents=True, exist_ok=True)
    if args.save_figures:
        figure_dir.mkdir(parents=True, exist_ok=True)

    for sample_index, image_path in enumerate(selected_paths, start=args.start_index):
        x_true, gt_gray = load_phase_object(image_path, args.image_size, cdtype, device)
        y = observe_cdp(x_true, operator, args.snr_db, args.seed + sample_index)

        tic = time.perf_counter()
        x0 = initializer.build(y, operator, cfg)
        x_hat, metadata = tfpnp_reconstruct(x0, y, operator, likelihood, cfg, args)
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
            f"iters={row['iterations']} sigma={row['final_sigma']:.3f} mu={row['final_mu']:.3f}"
        )

    report = {
        "baseline_id": baseline_id,
        "baseline_name": baseline_name,
        "description": description,
        "noise_model": f"snr_db={args.snr_db}",
        "pipeline": {
            "init": cfg.init,
            "solver": "pnp_admm",
            "likelihood": "amplitude",
            "prior": str(args.denoiser),
            "policy": "residual_driven_surrogate",
            "paper_alignment": (
                "Follows TFPnP's PnP-ADMM structure with automatic denoising-strength, "
                "penalty, and terminal-time decisions. The official learned RL actor weights "
                "are not included in this repository, so this baseline uses a measurement-residual "
                "policy surrogate instead of the paper's trained policy network."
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
