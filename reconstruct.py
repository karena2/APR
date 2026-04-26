from __future__ import annotations

import argparse
import json

import torch

from blocks.init import truncated_spectral as _truncated_spectral  # noqa: F401
from blocks.init import null as _null  # noqa: F401
from blocks.init import orthogonality_promoting as _orthogonality_promoting  # noqa: F401
from blocks.init import bregman_spectral as _bregman_spectral  # noqa: F401
from blocks.init import INITIALIZER_CHOICES
from blocks.likelihoods import LIKELIHOOD_CHOICES  # noqa: F401
from blocks.priors import diffusion_adapter as _diffusion  # noqa: F401
from blocks.priors import drunet_legacy as _drunet_legacy  # noqa: F401
from blocks.priors import identity as _identity_prior  # noqa: F401
from blocks.priors import latent_generator_adapter as _latent_generator  # noqa: F401
from blocks.priors import tv_legacy as _tv_legacy  # noqa: F401
from blocks.solvers import SOLVER_CHOICES
from config.schema import CDPConfig
from config.profiles import RUN_PROFILES
from core.operator_cdp import CDPOperator
from experiment import CDPExperiment
from utils.artifacts import save_history_plot, save_reconstruction_plot, write_history_csv
from utils.common import gen_random_gaussian_masks, get_dtypes
from utils.data import load_phase_sample
from utils.io import write_json


def build_parser() -> argparse.ArgumentParser:
    defaults = CDPConfig()
    parser = argparse.ArgumentParser(description="Minimal clean CLI for the rebuilt CDP framework.")
    parser.add_argument("--profile", default=None, choices=sorted(RUN_PROFILES))
    parser.add_argument("--init", default=defaults.init, choices=INITIALIZER_CHOICES)
    parser.add_argument("--solver", default=defaults.solver, choices=SOLVER_CHOICES)
    parser.add_argument("--prior", default=defaults.prior, choices=["none", "diffusion", "latent_generator", "tv_legacy", "drunet_legacy"])
    parser.add_argument("--likelihood", default=defaults.likelihood, choices=LIKELIHOOD_CHOICES)
    parser.add_argument("--image-size", type=int, default=defaults.image_size)
    parser.add_argument("--num-masks", type=int, default=defaults.num_masks)
    parser.add_argument("--mask-type", type=str, default=defaults.mask_type, choices=["gaussian"])
    parser.add_argument("--max-iters", type=int, default=defaults.max_iters)
    parser.add_argument("--step-size", type=float, default=defaults.step_size)
    parser.add_argument("--raar-beta", type=float, default=defaults.raar_beta)
    parser.add_argument("--hio-beta", type=float, default=defaults.hio_beta)
    parser.add_argument("--amplitude-flow-gamma", type=float, default=defaults.amplitude_flow_gamma)
    parser.add_argument("--admm-rho", type=float, default=defaults.admm_rho)
    parser.add_argument("--phasemax-step", type=float, default=defaults.phasemax_step)
    parser.add_argument("--prior-strength", type=float, default=defaults.prior_strength)
    parser.add_argument("--prior-every", type=int, default=defaults.prior_every)
    parser.add_argument("--prior-domain", type=str, default=defaults.prior_domain, choices=["phase", "cossin"])
    parser.add_argument("--tv-iters", type=int, default=defaults.tv_iters)
    parser.add_argument("--deep-prior-pretrained", type=str, default=defaults.deep_prior_pretrained)
    parser.add_argument("--diffusion-backbone", type=str, default=defaults.diffusion_backbone, choices=["adm"])
    parser.add_argument("--latent-backbone", type=str, default=defaults.latent_backbone, choices=["autoencoder"])
    parser.add_argument("--latent-dim", type=int, default=defaults.latent_dim)
    parser.add_argument("--latent-mid-dim", type=int, default=defaults.latent_mid_dim)
    parser.add_argument("--latent-steps", type=int, default=defaults.latent_steps)
    parser.add_argument("--latent-lr", type=float, default=defaults.latent_lr)
    parser.add_argument("--latent-model-path", type=str, default=defaults.latent_model_path)
    parser.add_argument("--init-power-iters", type=int, default=defaults.init_power_iters)
    parser.add_argument("--init-project", action=argparse.BooleanOptionalAction, default=defaults.init_project)
    parser.add_argument("--init-truncated-spectral-alpha", type=float, default=None)
    parser.add_argument("--init-robust-truncated-p", type=float, default=None)
    parser.add_argument("--init-truncated-p", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=defaults.init_truncated_kernel_size)
    parser.add_argument("--init-truncated-sigma", type=float, default=defaults.init_truncated_sigma)
    parser.add_argument("--init-null-frac", type=float, default=defaults.init_null_frac)
    parser.add_argument("--init-orthogonal-frac", type=float, default=defaults.init_orthogonal_frac)
    parser.add_argument("--init-bregman-divergence", type=str, default=defaults.init_bregman_divergence, choices=["kl", "poisson", "itakura_saito", "l2"])
    parser.add_argument("--init-bregman-tail", type=str, default=defaults.init_bregman_tail, choices=["upper", "lower", "two_sided"])
    parser.add_argument("--init-bregman-keep-frac", type=float, default=defaults.init_bregman_keep_frac)
    parser.add_argument("--init-bregman-clip-quantile", type=float, default=defaults.init_bregman_clip_quantile)
    parser.add_argument("--init-learned-model-path", type=str, default=defaults.init_learned_model_path)
    parser.add_argument("--init-learned-input", type=str, default=defaults.init_learned_input, choices=["log_intensity", "sqrt_intensity", "intensity"])
    parser.add_argument("--robust-loss", type=str, default=defaults.robust_loss, choices=["huber", "lad"])
    parser.add_argument("--robust-delta", type=float, default=defaults.robust_delta)
    parser.add_argument("--gaussian-noise-var", type=float, default=defaults.gaussian_noise_var)
    parser.add_argument("--gaussian-prox-iters", type=int, default=defaults.gaussian_prox_iters)
    parser.add_argument("--poisson-eps", type=float, default=defaults.poisson_eps)
    parser.add_argument("--poisson-gaussian-read-noise-var", type=float, default=defaults.poisson_gaussian_read_noise_var)
    parser.add_argument("--poisson-gaussian-background", type=float, default=defaults.poisson_gaussian_background)
    parser.add_argument("--poisson-gaussian-prox-iters", type=int, default=defaults.poisson_gaussian_prox_iters)
    parser.add_argument("--eps", type=float, default=defaults.eps)
    parser.add_argument("--snr-db", type=float, default=defaults.snr_db)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--precision", type=int, default=defaults.precision, choices=[32, 64])
    parser.add_argument("--device", type=str, default=defaults.device, choices=["cpu", "cuda"])
    parser.add_argument("--dataset-name", type=str, default=defaults.dataset_name)
    parser.add_argument("--split", type=str, default=defaults.split, choices=["train", "test"])
    parser.add_argument("--sample-index", type=int, default=defaults.sample_index)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--data-dir", type=str, default=defaults.data_dir)
    parser.add_argument("--save-dir", type=str, default=defaults.save_dir)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _build_config(args: argparse.Namespace) -> CDPConfig:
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
    cfg = CDPConfig(
        init=args.init,
        solver=args.solver,
        prior=args.prior,
        likelihood=args.likelihood,
        image_size=args.image_size,
        num_masks=args.num_masks,
        mask_type=args.mask_type,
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
        snr_db=args.snr_db,
        seed=args.seed,
        precision=args.precision,
        device=args.device,
        dataset_name=args.dataset_name,
        split=args.split,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
        sample_index=args.sample_index,
    )
    if args.profile is not None:
        profile = RUN_PROFILES[str(args.profile)]
        cfg = CDPConfig(**{**cfg.__dict__, **profile})
    return cfg


def main() -> None:
    args = build_parser().parse_args()
    cfg = _build_config(args)
    device = torch.device("cuda" if cfg.device == "cuda" and torch.cuda.is_available() else "cpu")
    dtype, cdtype = get_dtypes(cfg.precision)
    rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    rng.manual_seed(int(cfg.seed))
    masks = gen_random_gaussian_masks(rng=rng, n=cfg.image_size, snapshots=cfg.num_masks, dtype=dtype, device=device)
    operator = CDPOperator(masks=masks, dtype=dtype, cdtype=cdtype, device=device, normalize=cfg.normalize_operator)
    experiment = CDPExperiment(cfg)

    report = experiment.summary()
    report["profile"] = args.profile
    report["device_resolved"] = str(device)
    report["mask_shape"] = list(masks.shape)

    if not args.dry_run:
        x_true, label_name = load_phase_sample(
            dataset_name=cfg.dataset_name,
            data_dir=cfg.data_dir,
            image_size=cfg.image_size,
            split=cfg.split,
            sample_index=cfg.sample_index,
            batch_size=cfg.batch_size,
            cdtype=cdtype,
        )
        x_true = x_true.to(device=device, dtype=cdtype)
        y = operator.measure(x_true, snr_db=cfg.snr_db)
        x_hat, state = experiment.run(y, operator, x_true=x_true)
        report["measurement_shape"] = list(y.shape)
        report["ground_truth_shape"] = list(x_true.shape)
        report["reconstruction_shape"] = list(x_hat.shape)
        report["dataset_name"] = cfg.dataset_name
        report["split"] = cfg.split
        report["sample_index"] = int(cfg.sample_index)
        report["label_name"] = label_name
        report["history_length"] = len(state.history.get("iter", []))
        if state.history.get("loss"):
            report["final_loss"] = float(state.history["loss"][-1])
        if state.history.get("psnr"):
            report["init_psnr_db"] = float(state.history["psnr"][0])
            report["final_psnr_db"] = float(state.history["psnr"][-1])
            report["best_psnr_db"] = float(max(state.history["psnr"]))

        history_csv = write_history_csv(state.history, cfg.save_path / "history.csv")
        history_plot = save_history_plot(state.history, cfg.save_path / "history.png")
        recon_plot = save_reconstruction_plot(
            x_true=x_true,
            x_init=state.metadata["x_init"],
            x_hat=x_hat,
            image_size=cfg.image_size,
            path=cfg.save_path / "reconstruction.png",
            title=(
                f"{cfg.dataset_name} {cfg.split} idx={cfg.sample_index} | "
                f"init={cfg.init} | solver={cfg.solver} | likelihood={cfg.likelihood}"
            ),
            init_psnr_db=float(state.history["psnr"][0]) if state.history.get("psnr") else None,
            final_psnr_db=float(state.history["psnr"][-1]) if state.history.get("psnr") else None,
            final_loss=float(state.history["loss"][-1]) if state.history.get("loss") else None,
        )
        report["artifacts"] = {
            "history_csv": history_csv.as_posix(),
            "history_plot": history_plot.as_posix() if history_plot is not None else None,
            "reconstruction_plot": recon_plot.as_posix() if recon_plot is not None else None,
        }

    write_json(report, cfg.save_path / "bootstrap_report.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
