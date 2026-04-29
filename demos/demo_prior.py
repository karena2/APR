from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from blocks.init import truncated_spectral as _truncated_spectral  # noqa: F401
from blocks.init import null as _null  # noqa: F401
from blocks.init import orthogonality_promoting as _orthogonality_promoting  # noqa: F401
from blocks.init import bregman_spectral as _bregman_spectral  # noqa: F401
from blocks.init import INITIALIZER_CHOICES
from blocks.likelihoods import LIKELIHOOD_CHOICES  # noqa: F401
from blocks.priors import DEFAULT_PRIOR_PORTFOLIO, PRIOR_CHOICES  # noqa: F401
from blocks.solvers import SOLVER_CHOICES
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from experiment import CDPExperiment
from utils.artifacts import save_history_plot, save_reconstruction_plot, write_history_csv
from utils.common import gen_random_gaussian_masks, get_dtypes
from utils.data import iter_phase_samples
from utils.io import ensure_parent_dir, write_json
from utils.metrics import align_to_ground_truth, phase_image
from utils.prior_defaults import (
    DEFAULT_PRIOR_PARAMS_PATH,
    explicit_prior_cli_fields,
    load_prior_defaults,
    prior_params_for_name,
    resolve_prior_names,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare CDP priors using the same initializer, solver and likelihood.")
    parser.add_argument(
        "--priors",
        nargs="+",
        default=None,
        choices=["best", *PRIOR_CHOICES],
    )
    parser.add_argument("--prior-params-path", type=str, default=DEFAULT_PRIOR_PARAMS_PATH.as_posix())
    parser.add_argument("--use-prior-param-defaults", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init", type=str, default=CDPConfig().init, choices=INITIALIZER_CHOICES)
    parser.add_argument("--solver", type=str, default="admm", choices=SOLVER_CHOICES)
    parser.add_argument("--likelihood", type=str, default=CDPConfig().likelihood, choices=LIKELIHOOD_CHOICES)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--num-masks", type=int, default=8)
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--dataset-name", type=str, default="STL10")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--sample-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--save-dir", type=str, default="./runs/demo_prior")
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--step-size", type=float, default=1.0)
    parser.add_argument("--prior-strength", type=float, default=0.02)
    parser.add_argument("--prior-every", type=int, default=1)
    parser.add_argument("--prior-domain", type=str, default="phase", choices=["phase", "cossin"])
    parser.add_argument("--tv-iters", type=int, default=50)
    parser.add_argument("--deep-prior-pretrained", type=str, default="none")
    parser.add_argument("--diffusion-backbone", type=str, default="adm", choices=["adm"])
    parser.add_argument("--latent-backbone", type=str, default="autoencoder", choices=["autoencoder"])
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--latent-mid-dim", type=int, default=512)
    parser.add_argument("--latent-steps", type=int, default=50)
    parser.add_argument("--latent-lr", type=float, default=1e-2)
    parser.add_argument("--latent-model-path", type=str, default="none")
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-project", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init-truncated-spectral-alpha", type=float, default=None)
    parser.add_argument("--init-robust-truncated-p", type=float, default=None)
    parser.add_argument("--init-truncated-p", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=3)
    parser.add_argument("--init-truncated-sigma", type=float, default=1.0)
    parser.add_argument("--init-null-frac", type=float, default=CDPConfig().init_null_frac)
    parser.add_argument("--init-orthogonal-frac", type=float, default=CDPConfig().init_orthogonal_frac)
    parser.add_argument("--init-bregman-divergence", type=str, default=CDPConfig().init_bregman_divergence, choices=["kl", "poisson", "itakura_saito", "l2"])
    parser.add_argument("--init-bregman-tail", type=str, default=CDPConfig().init_bregman_tail, choices=["upper", "lower", "two_sided"])
    parser.add_argument("--init-bregman-keep-frac", type=float, default=CDPConfig().init_bregman_keep_frac)
    parser.add_argument("--init-bregman-clip-quantile", type=float, default=CDPConfig().init_bregman_clip_quantile)
    parser.add_argument("--init-learned-model-path", type=str, default=CDPConfig().init_learned_model_path)
    parser.add_argument("--init-learned-input", type=str, default=CDPConfig().init_learned_input, choices=["log_intensity", "sqrt_intensity", "intensity"])
    parser.add_argument("--robust-loss", type=str, default=CDPConfig().robust_loss, choices=["huber", "lad"])
    parser.add_argument("--robust-delta", type=float, default=CDPConfig().robust_delta)
    parser.add_argument("--gaussian-noise-var", type=float, default=CDPConfig().gaussian_noise_var)
    parser.add_argument("--gaussian-prox-iters", type=int, default=CDPConfig().gaussian_prox_iters)
    parser.add_argument("--poisson-eps", type=float, default=1e-8)
    parser.add_argument("--poisson-gaussian-read-noise-var", type=float, default=CDPConfig().poisson_gaussian_read_noise_var)
    parser.add_argument("--poisson-gaussian-background", type=float, default=CDPConfig().poisson_gaussian_background)
    parser.add_argument("--poisson-gaussian-prox-iters", type=int, default=CDPConfig().poisson_gaussian_prox_iters)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--raar-beta", type=float, default=0.5)
    parser.add_argument("--hio-beta", type=float, default=0.9)
    parser.add_argument("--amplitude-flow-gamma", type=float, default=0.7)
    parser.add_argument("--admm-rho", type=float, default=1.0)
    parser.add_argument("--phasemax-step", type=float, default=0.1)
    return parser


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _build_config(args: argparse.Namespace, prior_name: str, save_dir: str, prior_param_overrides: dict[str, object] | None = None) -> CDPConfig:
    prior_param_overrides = {} if prior_param_overrides is None else dict(prior_param_overrides)
    defaults = CDPConfig()
    deprecated_trunc_p = args.init_truncated_p
    init_truncated_spectral_alpha = args.init_truncated_spectral_alpha
    if init_truncated_spectral_alpha is None:
        init_truncated_spectral_alpha = (
            deprecated_trunc_p if deprecated_trunc_p is not None else defaults.init_truncated_spectral_alpha
        )
    init_robust_truncated_p = args.init_robust_truncated_p
    if init_robust_truncated_p is None:
        init_robust_truncated_p = deprecated_trunc_p if deprecated_trunc_p is not None else defaults.init_robust_truncated_p

    def _value(name: str):
        return prior_param_overrides.get(name, getattr(args, name))

    return CDPConfig(
        init=args.init,
        solver=args.solver,
        prior=prior_name,
        likelihood=args.likelihood,
        image_size=args.image_size,
        num_masks=args.num_masks,
        max_iters=args.max_iters,
        step_size=args.step_size,
        prior_strength=_value("prior_strength"),
        prior_every=_value("prior_every"),
        prior_domain=_value("prior_domain"),
        tv_iters=_value("tv_iters"),
        deep_prior_pretrained=_value("deep_prior_pretrained"),
        diffusion_backbone=_value("diffusion_backbone"),
        latent_backbone=_value("latent_backbone"),
        latent_dim=_value("latent_dim"),
        latent_mid_dim=_value("latent_mid_dim"),
        latent_steps=_value("latent_steps"),
        latent_lr=_value("latent_lr"),
        latent_model_path=_value("latent_model_path"),
        init_power_iters=args.init_power_iters,
        init_project=args.init_project,
        init_truncated_spectral_alpha=init_truncated_spectral_alpha,
        init_robust_truncated_p=init_robust_truncated_p,
        init_truncated_kernel_size=args.init_truncated_kernel_size,
        init_truncated_sigma=args.init_truncated_sigma,
        init_null_frac=args.init_null_frac,
        init_orthogonal_frac=args.init_orthogonal_frac,
        init_bregman_divergence=args.init_bregman_divergence,
        init_bregman_tail=args.init_bregman_tail,
        init_bregman_keep_frac=args.init_bregman_keep_frac,
        init_bregman_clip_quantile=args.init_bregman_clip_quantile,
        init_learned_model_path=args.init_learned_model_path,
        init_learned_input=args.init_learned_input,
        robust_loss=args.robust_loss,
        robust_delta=args.robust_delta,
        gaussian_noise_var=args.gaussian_noise_var,
        gaussian_prox_iters=args.gaussian_prox_iters,
        poisson_eps=args.poisson_eps,
        poisson_gaussian_read_noise_var=args.poisson_gaussian_read_noise_var,
        poisson_gaussian_background=args.poisson_gaussian_background,
        poisson_gaussian_prox_iters=args.poisson_gaussian_prox_iters,
        eps=args.eps,
        raar_beta=args.raar_beta,
        hio_beta=args.hio_beta,
        amplitude_flow_gamma=args.amplitude_flow_gamma,
        admm_rho=args.admm_rho,
        phasemax_step=args.phasemax_step,
        snr_db=args.snr_db,
        seed=args.seed,
        precision=args.precision,
        device=args.device,
        dataset_name=args.dataset_name,
        split=args.split,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        save_dir=save_dir,
    )


def _make_operator(args: argparse.Namespace, device: torch.device, dtype, cdtype) -> tuple[CDPOperator, torch.Tensor]:
    rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    rng.manual_seed(int(args.seed))
    masks = gen_random_gaussian_masks(
        rng=rng,
        n=args.image_size,
        snapshots=args.num_masks,
        dtype=dtype,
        device=device,
    )
    operator = CDPOperator(
        masks=masks,
        dtype=dtype,
        cdtype=cdtype,
        device=device,
        normalize=True,
    )
    return operator, masks


def _make_synthetic_samples(sample_indices: list[int], image_size: int, cdtype, device: torch.device, seed: int):
    for sample_index in sample_indices:
        gen = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
        gen.manual_seed(int(seed) + 50_000 + int(sample_index))
        phase = 2.0 * torch.pi * torch.rand((1, image_size * image_size), generator=gen, device=device) - torch.pi
        x_true = torch.exp(1j * phase).to(dtype=cdtype)
        yield int(sample_index), x_true, f"synthetic_{sample_index}"


def _iter_samples(args: argparse.Namespace, cdtype, device: torch.device):
    sample_indices = [int(idx) for idx in args.sample_indices]
    if args.synthetic:
        yield from _make_synthetic_samples(sample_indices, args.image_size, cdtype, device, args.seed)
        return
    for sample_index, x_true, label_name in iter_phase_samples(
        dataset_name=args.dataset_name,
        data_dir=args.data_dir,
        image_size=args.image_size,
        split=args.split,
        sample_indices=sample_indices,
        batch_size=args.batch_size,
        cdtype=cdtype,
    ):
        yield int(sample_index), x_true.to(device=device, dtype=cdtype), label_name


def _write_rows_csv(rows: list[dict[str, object]], path: Path) -> None:
    ensure_parent_dir(path)
    fieldnames = [
        "sample_index",
        "label_name",
        "prior",
        "init_psnr_db",
        "final_psnr_db",
        "final_loss",
        "history_length",
        "prior_applications",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_summary_csv(rows: list[dict[str, object]], path: Path) -> None:
    ensure_parent_dir(path)
    fieldnames = [
        "rank",
        "prior",
        "mean_init_psnr_db",
        "mean_final_psnr_db",
        "mean_final_loss",
        "num_samples",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            writer.writerow({"rank": rank, **{key: row.get(key) for key in fieldnames if key != "rank"}})


def _save_prior_comparison_plot(
    sample_index: int,
    label_name: str,
    x_true: torch.Tensor,
    init_name: str,
    solver_name: str,
    likelihood_name: str,
    init_psnr_db: float | None,
    prior_rows: list[dict[str, object]],
    image_size: int,
    output_dir: Path,
) -> str | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return None

    cols = len(prior_rows) + 2
    fig, axes = plt.subplots(1, cols, figsize=(4.0 * cols, 5.6))
    axes = list(axes.flat) if hasattr(axes, "flat") else list(axes)

    axes[0].imshow(phase_image(x_true, image_size), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[0].set_title(f"GT\n{label_name}")
    axes[0].axis("off")

    x_init = align_to_ground_truth(prior_rows[0]["x_init"], x_true)
    init_lines = [init_name]
    if init_psnr_db is not None:
        init_lines.append(f"PSNR={float(init_psnr_db):.2f} dB")
    axes[1].imshow(phase_image(x_init, image_size), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[1].set_title("\n".join(init_lines))
    axes[1].axis("off")

    for idx, row in enumerate(prior_rows, start=2):
        x_hat = align_to_ground_truth(row["x_hat"], x_true)
        axes[idx].imshow(phase_image(x_hat, image_size), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        title_lines = [str(row["prior"])]
        if row["final_psnr_db"] is not None:
            title_lines.append(f"PSNR={float(row['final_psnr_db']):.2f} dB")
        if row["prior_applications"] is not None:
            title_lines.append(f"prior={int(row['prior_applications'])}x")
        axes[idx].set_title("\n".join(title_lines))
        axes[idx].axis("off")

    fig.suptitle(f"{label_name} | init={init_name} | solver={solver_name} | likelihood={likelihood_name}", fontsize=12)
    fig.tight_layout()
    output_path = output_dir / f"sample_{sample_index}_prior_comparison.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path.as_posix()


def main() -> None:
    args = build_parser().parse_args()
    prior_defaults = (
        load_prior_defaults(args.prior_params_path)
        if args.use_prior_param_defaults
        else {
            "best_prior": DEFAULT_PRIOR_PORTFOLIO[0],
            "default_demo_priors": DEFAULT_PRIOR_PORTFOLIO,
            "shared": {},
            "priors": {},
            "path": args.prior_params_path,
        }
    )
    explicit_prior_fields = explicit_prior_cli_fields()
    resolved_priors = resolve_prior_names(args.priors, prior_defaults)
    device = _resolve_device(args.device)
    dtype, cdtype = get_dtypes(args.precision)
    operator, masks = _make_operator(args, device, dtype, cdtype)
    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_run_rows: list[dict[str, object]] = []
    sample_reports: list[dict[str, object]] = []

    for sample_index, x_true, label_name in _iter_samples(args, cdtype, device):
        y = operator.measure(x_true, snr_db=args.snr_db)
        sample_dir = output_dir / f"sample_{sample_index}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        sample_rows: list[dict[str, object]] = []
        sample_plot_rows: list[dict[str, object]] = []

        for prior_name in resolved_priors:
            run_dir = sample_dir / prior_name
            prior_param_overrides = (
                prior_params_for_name(prior_name, prior_defaults, explicit_prior_fields)
                if args.use_prior_param_defaults
                else {}
            )
            cfg = _build_config(args, prior_name=prior_name, save_dir=str(run_dir), prior_param_overrides=prior_param_overrides)
            experiment = CDPExperiment(cfg)
            x_hat, state = experiment.run(y, operator, x_true=x_true)

            history_csv = write_history_csv(state.history, run_dir / "history.csv")
            history_plot = save_history_plot(state.history, run_dir / "history.png")
            recon_plot = save_reconstruction_plot(
                x_true=x_true,
                x_init=state.metadata["x_init"],
                x_hat=x_hat,
                image_size=args.image_size,
                path=run_dir / "reconstruction.png",
                title=f"{label_name} | init={args.init} | solver={args.solver} | likelihood={args.likelihood} | prior={prior_name}",
                init_psnr_db=float(state.history["psnr"][0]) if state.history.get("psnr") else None,
                final_psnr_db=float(state.history["psnr"][-1]) if state.history.get("psnr") else None,
                final_loss=float(state.history["loss"][-1]) if state.history.get("loss") else None,
            )

            row = {
                "sample_index": int(sample_index),
                "label_name": label_name,
                "prior": prior_name,
                "init_psnr_db": float(state.history["psnr"][0]) if state.history.get("psnr") else None,
                "final_psnr_db": float(state.history["psnr"][-1]) if state.history.get("psnr") else None,
                "final_loss": float(state.history["loss"][-1]) if state.history.get("loss") else None,
                "history_length": len(state.history.get("iter", [])),
                "prior_applications": int(state.metadata.get("prior_applications", 0)),
                "applied_prior_params": prior_param_overrides,
                "artifacts": {
                    "history_csv": history_csv.as_posix(),
                    "history_plot": history_plot.as_posix() if history_plot is not None else None,
                    "reconstruction_plot": recon_plot.as_posix() if recon_plot is not None else None,
                },
            }
            sample_plot_rows.append(
                {
                    **row,
                    "x_init": state.metadata["x_init"].detach().clone(),
                    "x_hat": x_hat.detach().clone(),
                }
            )
            sample_rows.append(row)
            per_run_rows.append({key: value for key, value in row.items() if key not in {"artifacts", "applied_prior_params"}})

        sample_rows.sort(
            key=lambda row: (
                -float(row["final_psnr_db"]) if row["final_psnr_db"] is not None else float("inf"),
                float(row["final_loss"]) if row["final_loss"] is not None else float("inf"),
            )
        )
        sample_plot_rows.sort(
            key=lambda row: (
                -float(row["final_psnr_db"]) if row["final_psnr_db"] is not None else float("inf"),
                float(row["final_loss"]) if row["final_loss"] is not None else float("inf"),
            )
        )
        comparison_plot = _save_prior_comparison_plot(
            sample_index=int(sample_index),
            label_name=label_name,
            x_true=x_true,
            init_name=args.init,
            solver_name=args.solver,
            likelihood_name=args.likelihood,
            init_psnr_db=float(sample_plot_rows[0]["init_psnr_db"]) if sample_plot_rows and sample_plot_rows[0]["init_psnr_db"] is not None else None,
            prior_rows=sample_plot_rows,
            image_size=args.image_size,
            output_dir=sample_dir,
        )
        sample_reports.append(
            {
                "sample_index": int(sample_index),
                "label_name": label_name,
                "comparison_plot": comparison_plot,
                "results": sample_rows,
            }
        )

    grouped: dict[str, list[dict[str, object]]] = {}
    for row in per_run_rows:
        grouped.setdefault(str(row["prior"]), []).append(row)

    summary_rows = []
    for prior_name, rows in grouped.items():
        summary_rows.append(
            {
                "prior": prior_name,
                "mean_init_psnr_db": float(mean(float(row["init_psnr_db"]) for row in rows if row["init_psnr_db"] is not None)),
                "mean_final_psnr_db": float(mean(float(row["final_psnr_db"]) for row in rows if row["final_psnr_db"] is not None)),
                "mean_final_loss": float(mean(float(row["final_loss"]) for row in rows if row["final_loss"] is not None)),
                "num_samples": len(rows),
            }
        )
    summary_rows.sort(key=lambda row: (-float(row["mean_final_psnr_db"]), float(row["mean_final_loss"])))

    report = {
        "config": {
            **asdict(
                CDPConfig(
                    init=args.init,
                    solver=args.solver,
                    likelihood=args.likelihood,
                    image_size=args.image_size,
                    num_masks=args.num_masks,
                    max_iters=args.max_iters,
                    step_size=args.step_size,
                    raar_beta=args.raar_beta,
                    hio_beta=args.hio_beta,
                    amplitude_flow_gamma=args.amplitude_flow_gamma,
                    admm_rho=args.admm_rho,
                    phasemax_step=args.phasemax_step,
                    prior_strength=args.prior_strength,
                    prior_every=args.prior_every,
                    prior_domain=args.prior_domain,
                    tv_iters=args.tv_iters,
                    deep_prior_pretrained=args.deep_prior_pretrained,
                    diffusion_backbone=args.diffusion_backbone,
                    latent_backbone=args.latent_backbone,
                    latent_dim=args.latent_dim,
                    latent_mid_dim=args.latent_mid_dim,
                    latent_steps=args.latent_steps,
                    latent_lr=args.latent_lr,
                    latent_model_path=args.latent_model_path,
                    init_power_iters=args.init_power_iters,
                    init_project=args.init_project,
                    init_truncated_spectral_alpha=(
                        args.init_truncated_spectral_alpha
                        if args.init_truncated_spectral_alpha is not None
                        else (
                            args.init_truncated_p
                            if args.init_truncated_p is not None
                            else CDPConfig().init_truncated_spectral_alpha
                        )
                    ),
                    init_robust_truncated_p=(
                        args.init_robust_truncated_p
                        if args.init_robust_truncated_p is not None
                        else (args.init_truncated_p if args.init_truncated_p is not None else CDPConfig().init_robust_truncated_p)
                    ),
                    init_truncated_kernel_size=args.init_truncated_kernel_size,
                    init_truncated_sigma=args.init_truncated_sigma,
                    init_null_frac=args.init_null_frac,
                    init_orthogonal_frac=args.init_orthogonal_frac,
                    init_bregman_divergence=args.init_bregman_divergence,
                    init_bregman_tail=args.init_bregman_tail,
                    init_bregman_keep_frac=args.init_bregman_keep_frac,
                    init_bregman_clip_quantile=args.init_bregman_clip_quantile,
                    init_learned_model_path=args.init_learned_model_path,
                    init_learned_input=args.init_learned_input,
                    robust_loss=args.robust_loss,
                    robust_delta=args.robust_delta,
                    gaussian_noise_var=args.gaussian_noise_var,
                    gaussian_prox_iters=args.gaussian_prox_iters,
                    poisson_eps=args.poisson_eps,
                    poisson_gaussian_read_noise_var=args.poisson_gaussian_read_noise_var,
                    poisson_gaussian_background=args.poisson_gaussian_background,
                    poisson_gaussian_prox_iters=args.poisson_gaussian_prox_iters,
                    eps=args.eps,
                    snr_db=args.snr_db,
                    seed=args.seed,
                    precision=args.precision,
                    device=args.device,
                    dataset_name=args.dataset_name,
                    split=args.split,
                    batch_size=args.batch_size,
                    data_dir=args.data_dir,
                    save_dir=args.save_dir,
                )
            ),
            "priors": resolved_priors,
            "requested_priors": list(args.priors) if args.priors is not None else None,
            "best_prior": str(prior_defaults.get("best_prior", DEFAULT_PRIOR_PORTFOLIO[0])),
            "default_demo_priors": list(prior_defaults.get("default_demo_priors", DEFAULT_PRIOR_PORTFOLIO)),
            "prior_params_path": str(prior_defaults.get("path", args.prior_params_path)),
            "use_prior_param_defaults": bool(args.use_prior_param_defaults),
            "explicit_prior_cli_fields": sorted(explicit_prior_fields),
            "prior_param_defaults": {
                prior_name: prior_params_for_name(prior_name, prior_defaults, explicit_prior_fields)
                for prior_name in resolved_priors
            },
            "sample_indices": [int(idx) for idx in args.sample_indices],
            "synthetic": bool(args.synthetic),
            "device_resolved": str(device),
            "mask_shape": list(masks.shape),
        },
        "summary": summary_rows,
        "samples": sample_reports,
    }

    write_json(report, output_dir / "report.json")
    _write_rows_csv(per_run_rows, output_dir / "per_run.csv")
    _write_summary_csv(summary_rows, output_dir / "summary.csv")

    print(json.dumps(report["summary"], indent=2))
    print(f"Saved demo outputs to: {output_dir.as_posix()}")


if __name__ == "__main__":
    main()
