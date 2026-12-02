from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev

import torch

from Agent.controller import AgentController, AgentRLConfig, AgentRollout
from Agent.switcher import AgenticCDPSwitcher
from baselines.common import (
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
from blocks.init import bregman_spectral as _bregman_spectral  # noqa: F401
from blocks.init import filtered_spectral as _filtered_spectral  # noqa: F401
from blocks.init import null as _null  # noqa: F401
from blocks.init import truncated_spectral as _truncated_spectral  # noqa: F401
from blocks.init.base import INITIALIZER_REGISTRY
from config.schema import CDPConfig
from utils.common import get_dtypes
from utils.io import write_json
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="B12 agentic CDP selector: PPO over solvers, likelihoods, priors, and key hyperparameters."
    )
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "all"])
    parser.add_argument("--train-split", type=str, default="train", choices=["train", "validation", "all"])
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/B12_agentic_selector")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default=4)
    parser.add_argument("--mask-design", type=str, default="uniform_phase", choices=["gaussian", "uniform_phase", "binary_j"])
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=10000, help="Use all train images when set to 0.")
    parser.add_argument("--train-start-index", type=int, default=0)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--train-epochs", type=int, default=20)
    parser.add_argument("--train-lr", type=float, default=1e-5)
    parser.add_argument("--val-every", type=int, default=1, help="Run lightweight validation every N epochs. Use 0 to disable.")
    parser.add_argument("--val-samples", type=int, default=4, help="Number of validation images used during training diagnostics.")
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--action-seed",
        type=int,
        default=None,
        help="Seed of the random stream from which the actions of the policy are sampled. Not seeded when omitted.",
    )
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--init", type=str, default="truncated_spectral")
    parser.add_argument("--max-iters", type=int, default=24)
    parser.add_argument("--step-size", type=float, default=0.01)
    parser.add_argument("--admm-rho", type=float, default=3.5)
    parser.add_argument("--raar-beta", type=float, default=0.55)
    parser.add_argument("--prior-strength", type=float, default=0.0)
    parser.add_argument("--prior-every", type=int, default=1)
    parser.add_argument("--prior-domain", type=str, default="phase", choices=["phase", "cossin"])
    parser.add_argument("--deep-prior-pretrained", type=str, default="download")
    parser.add_argument("--learned-action-checkpoint", type=str, default="runs/baselines/B8A_unrolled_raf/checkpoint.pt")
    parser.add_argument("--learned-action-layers", type=int, default=12)
    parser.add_argument("--learned-action-channels", type=int, default=32)
    parser.add_argument("--learned-action-denoiser", type=str, default="small", choices=["small", "drunet", "none"])
    parser.add_argument("--learned-action-drunet-pretrained", type=str, default="download")
    parser.add_argument("--learned-action-drunet-sigma", type=float, default=0.02)
    parser.add_argument("--learned-action-drunet-domain", type=str, default="phase", choices=["phase", "cossin"])
    parser.add_argument("--learned-action-drunet-max-batch", type=int, default=96)
    parser.add_argument(
        "--learned-action-use-agent-step",
        action="store_true",
        help="Unrolled RAF action: take the step size chosen by the agent instead of the learned step of the layer.",
    )
    parser.add_argument("--robust-loss", type=str, default="huber", choices=["huber", "lad"])
    parser.add_argument("--robust-delta", type=float, default=0.02)
    parser.add_argument("--gaussian-noise-var", type=float, default=1.0)
    parser.add_argument("--gaussian-prox-iters", type=int, default=8)
    parser.add_argument("--online-batch-frac", type=float, default=0.5)
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-project", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init-null-frac", type=float, default=0.75)
    parser.add_argument("--init-truncated-spectral-alpha", type=float, default=1.0)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=5)
    parser.add_argument("--init-truncated-sigma", type=float, default=1.25)
    parser.add_argument("--init-bregman-divergence", type=str, default="kl", choices=["kl", "poisson", "itakura_saito", "l2"])
    parser.add_argument("--init-bregman-tail", type=str, default="upper", choices=["upper", "lower", "two_sided"])
    parser.add_argument("--init-bregman-keep-frac", type=float, default=0.25)
    parser.add_argument("--init-bregman-clip-quantile", type=float, default=1.0)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--solver-portfolio", nargs="+", default=list(AgenticCDPSwitcher.DEFAULT_SOLVERS))
    parser.add_argument("--likelihood-portfolio", nargs="+", default=list(AgenticCDPSwitcher.DEFAULT_LIKELIHOODS))
    parser.add_argument("--prior-portfolio", nargs="+", default=list(AgenticCDPSwitcher.DEFAULT_PRIORS))
    parser.add_argument("--step-size-min", type=float, default=1e-4)
    parser.add_argument("--step-size-max", type=float, default=1.0)
    parser.add_argument("--rho-min", type=float, default=2.0)
    parser.add_argument("--rho-max", type=float, default=5.0)
    parser.add_argument("--raar-beta-min", type=float, default=0.35)
    parser.add_argument("--raar-beta-max", type=float, default=0.75)
    parser.add_argument("--prior-strength-min", type=float, default=0.0)
    parser.add_argument("--prior-strength-max", type=float, default=0.02)
    parser.add_argument("--reward-type", type=str, default="psnr", choices=["psnr", "amplitude"])
    parser.add_argument("--rl-iter-cost", type=float, default=0.0)
    parser.add_argument("--rl-conv-coef", type=float, default=0.0)
    parser.add_argument("--rl-terminal-weight", type=float, default=0.1)
    parser.add_argument("--rl-discount", type=float, default=0.95)
    parser.add_argument("--rl-entropy-beta", type=float, default=1e-3)
    parser.add_argument("--rl-value-coef", type=float, default=0.5)
    parser.add_argument("--rl-gae-lambda", type=float, default=0.95)
    parser.add_argument("--rl-ppo-clip", type=float, default=0.2)
    parser.add_argument("--rl-ppo-epochs", type=int, default=4)
    parser.add_argument("--rl-ppo-minibatch-size", type=int, default=256)
    parser.add_argument("--rl-max-grad-norm", type=float, default=0.5)
    parser.add_argument("--rl-target-kl", type=float, default=0.03)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--fixed-continuous-actions", action="store_true")
    parser.add_argument("--random-library-actions", action="store_true")
    parser.add_argument(
        "--force-solver",
        type=str,
        default="",
        help="Evaluation only: use this solver of the portfolio at every iteration instead of the policy's choice.",
    )
    parser.add_argument(
        "--force-likelihood",
        type=str,
        default="",
        help="Evaluation only: use this likelihood of the portfolio at every iteration.",
    )
    parser.add_argument(
        "--force-prior",
        type=str,
        default="",
        help="Evaluation only: use this prior of the portfolio at every iteration.",
    )
    parser.add_argument(
        "--stochastic-eval-actions",
        action="store_true",
        help="Sample controller actions during validation/evaluation instead of taking argmax actions.",
    )
    parser.add_argument("--save-figures", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-reconstructions", action="store_true")
    return parser


def build_config(args: argparse.Namespace, device: torch.device) -> CDPConfig:
    return CDPConfig(
        init=args.init,
        solver="agentic_selector",
        likelihood="agentic_selector",
        prior="agentic_selector",
        image_size=args.image_size,
        num_masks=args.num_masks,
        mask_type=args.mask_design,
        max_iters=args.max_iters,
        step_size=args.step_size,
        admm_rho=args.admm_rho,
        raar_beta=args.raar_beta,
        prior_strength=args.prior_strength,
        prior_every=args.prior_every,
        prior_domain=args.prior_domain,
        deep_prior_pretrained=args.deep_prior_pretrained,
        learned_action_checkpoint=args.learned_action_checkpoint,
        learned_action_layers=args.learned_action_layers,
        learned_action_channels=args.learned_action_channels,
        learned_action_denoiser=args.learned_action_denoiser,
        learned_action_drunet_pretrained=args.learned_action_drunet_pretrained,
        learned_action_drunet_sigma=args.learned_action_drunet_sigma,
        learned_action_drunet_domain=args.learned_action_drunet_domain,
        learned_action_drunet_max_batch=args.learned_action_drunet_max_batch,
        learned_action_use_agent_step=bool(args.learned_action_use_agent_step),
        robust_loss=args.robust_loss,
        robust_delta=args.robust_delta,
        gaussian_noise_var=args.gaussian_noise_var,
        gaussian_prox_iters=args.gaussian_prox_iters,
        online_batch_frac=args.online_batch_frac,
        init_power_iters=args.init_power_iters,
        init_project=args.init_project,
        init_null_frac=args.init_null_frac,
        init_truncated_spectral_alpha=args.init_truncated_spectral_alpha,
        init_truncated_kernel_size=args.init_truncated_kernel_size,
        init_truncated_sigma=args.init_truncated_sigma,
        init_bregman_divergence=args.init_bregman_divergence,
        init_bregman_tail=args.init_bregman_tail,
        init_bregman_keep_frac=args.init_bregman_keep_frac,
        init_bregman_clip_quantile=args.init_bregman_clip_quantile,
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


def build_agent_config(args: argparse.Namespace) -> AgentRLConfig:
    forced = {
        "solver": (args.force_solver, args.solver_portfolio),
        "likelihood": (args.force_likelihood, args.likelihood_portfolio),
        "prior": (args.force_prior, args.prior_portfolio),
    }
    for component, (name, portfolio) in forced.items():
        if not name:
            continue
        if not args.eval_only:
            raise SystemExit(f"--force-{component} is an evaluation-time intervention; add --eval-only.")
        if name not in portfolio:
            raise SystemExit(f"--force-{component} {name} is not in the {component} portfolio {list(portfolio)}.")
    return AgentRLConfig(
        step_size_min=args.step_size_min,
        step_size_max=args.step_size_max,
        rho_min=args.rho_min,
        rho_max=args.rho_max,
        raar_beta_min=args.raar_beta_min,
        raar_beta_max=args.raar_beta_max,
        prior_strength_min=args.prior_strength_min,
        prior_strength_max=args.prior_strength_max,
        iter_cost=args.rl_iter_cost,
        convergence_weight=args.rl_conv_coef,
        terminal_weight=args.rl_terminal_weight,
        reward_type=args.reward_type,
        discount=args.rl_discount,
        entropy_beta=args.rl_entropy_beta,
        value_coef=args.rl_value_coef,
        gae_lambda=args.rl_gae_lambda,
        ppo_clip=args.rl_ppo_clip,
        ppo_epochs=args.rl_ppo_epochs,
        ppo_minibatch_size=args.rl_ppo_minibatch_size,
        max_grad_norm=args.rl_max_grad_norm,
        target_kl=args.rl_target_kl,
        fixed_continuous_actions=bool(args.fixed_continuous_actions),
        fixed_step_size=float(args.step_size),
        fixed_rho=float(args.admm_rho),
        fixed_raar_beta=float(args.raar_beta),
        fixed_prior_strength=float(args.prior_strength),
        random_library_actions=bool(args.random_library_actions),
        forced_solver=args.force_solver,
        forced_likelihood=args.force_likelihood,
        forced_prior=args.force_prior,
    )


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
    if max_train > 0:
        train_paths = train_paths[:max_train]
    return train_paths


def evaluate_controller_subset(
    args: argparse.Namespace,
    controller: AgentController,
    switcher: AgenticCDPSwitcher,
    operator,
    cfg: CDPConfig,
    cdtype: torch.dtype,
    device: torch.device,
    max_samples: int,
) -> dict[str, float]:
    image_paths = list_images(Path(args.data_dir).expanduser(), args.split)
    selected_paths = image_paths[args.start_index : args.start_index + max(0, int(max_samples))]
    if not selected_paths:
        return {"val_phase_psnr_db": 0.0, "val_init_phase_psnr_db": 0.0, "val_psnr_gain_db": 0.0}

    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    was_training = controller.training
    controller.eval()
    psnrs = []
    init_psnrs = []
    action_rows: list[dict[str, object]] = []
    batch_size = max(1, int(args.eval_batch_size))
    with torch.no_grad():
        for offset in range(0, len(selected_paths), batch_size):
            batch_paths = selected_paths[offset : offset + batch_size]
            sample_start = int(args.start_index) + offset
            x_true, _ = load_phase_batch(batch_paths, args.image_size, cdtype, device)
            y = observe_cdp_batch(x_true, operator, args.snr_db, int(args.seed) + sample_start)
            x0 = initializer.build(y, operator, cfg)
            x_hat, _, actions = switcher.forward(
                x0,
                y,
                operator,
                mode="rl",
                controller=controller,
                rollout=None,
                x_true=x_true,
                deterministic=not args.stochastic_eval_actions,
                store_history=False,
                return_actions=True,
            )
            for batch_index in range(x_true.shape[0]):
                init_psnrs.append(float(compute_global_phase_psnr(x0[batch_index : batch_index + 1], x_true[batch_index : batch_index + 1])))
                psnrs.append(float(compute_global_phase_psnr(x_hat[batch_index : batch_index + 1], x_true[batch_index : batch_index + 1])))
            for batch_index in range(x_true.shape[0]):
                sample_index = sample_start + batch_index
                for action in actions:
                    action_rows.append({"sample_index": int(sample_index), **action})

    if was_training:
        controller.train()
    val_psnr = float(mean(psnrs)) if psnrs else 0.0
    init_psnr = float(mean(init_psnrs)) if init_psnrs else 0.0
    action_summary = summarize_actions(action_rows)
    return {
        "val_phase_psnr_db": val_psnr,
        "val_init_phase_psnr_db": init_psnr,
        "val_psnr_gain_db": val_psnr - init_psnr,
        "val_solver_counts": action_summary.get("solver_counts", {}),
        "val_likelihood_counts": action_summary.get("likelihood_counts", {}),
        "val_raar_beta_mean": action_summary.get("raar_beta_mean"),
        "val_rho_mean": action_summary.get("admm_rho_mean"),
        "val_step_size_mean": action_summary.get("step_size_mean"),
    }


def maybe_load_checkpoint(controller: AgentController, optimizer: torch.optim.Optimizer, checkpoint: Path, device: torch.device) -> bool:
    if not checkpoint.exists():
        return False
    payload = torch.load(checkpoint, map_location=device)
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    if metadata:
        expected = {
            "solver_portfolio": controller.solver_names,
            "likelihood_portfolio": controller.likelihood_names,
            "prior_portfolio": controller.prior_names,
        }
        for key, value in expected.items():
            saved = metadata.get(key)
            if saved is not None and list(saved) != value:
                print(
                    f"[B12] ignoring incompatible checkpoint {checkpoint}: "
                    f"{key}={saved} does not match {value}.",
                    flush=True,
                )
                return False
    state_dict = payload.get("controller_state_dict", payload)
    controller.load_state_dict(state_dict)
    if "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return True


def save_checkpoint(
    controller: AgentController,
    optimizer: torch.optim.Optimizer,
    checkpoint: Path,
    metadata: dict[str, object],
) -> None:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "controller_state_dict": controller.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": metadata,
        },
        checkpoint,
    )


def build_checkpoint_metadata(
    args: argparse.Namespace,
    cfg: CDPConfig,
    agent_cfg: AgentRLConfig,
    history: list[dict[str, object]],
) -> dict[str, object]:
    last_completed_epoch = int(float(history[-1]["epoch"])) if history else 0
    return {
        "config": asdict(cfg),
        "agent_config": asdict(agent_cfg),
        "solver_portfolio": list(args.solver_portfolio),
        "likelihood_portfolio": list(args.likelihood_portfolio),
        "prior_portfolio": list(args.prior_portfolio),
        "history": history,
        "last_completed_epoch": last_completed_epoch,
        "total_requested_epochs": int(args.train_epochs),
    }


def save_epoch_checkpoint(
    args: argparse.Namespace,
    controller: AgentController,
    optimizer: torch.optim.Optimizer,
    checkpoint_path: Path,
    cfg: CDPConfig,
    agent_cfg: AgentRLConfig,
    history: list[dict[str, object]],
) -> None:
    metadata = build_checkpoint_metadata(args, cfg, agent_cfg, history)
    latest_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_latest{checkpoint_path.suffix}")
    epoch = int(metadata["last_completed_epoch"])
    epoch_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_epoch_{epoch:03d}{checkpoint_path.suffix}")
    save_checkpoint(controller, optimizer, latest_path, metadata)
    save_checkpoint(controller, optimizer, epoch_path, metadata)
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
        f"[agent train] saved epoch checkpoint: {latest_path.as_posix()} "
        f"(last_completed_epoch={epoch})",
        flush=True,
    )


def train_controller(
    args: argparse.Namespace,
    controller: AgentController,
    switcher: AgenticCDPSwitcher,
    optimizer: torch.optim.Optimizer,
    operator,
    cfg: CDPConfig,
    agent_cfg: AgentRLConfig,
    cdtype: torch.dtype,
    device: torch.device,
    checkpoint_path: Path,
) -> list[dict[str, object]]:
    train_paths = select_train_paths(args)
    if not train_paths:
        raise ValueError("No training samples selected.")
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    history: list[dict[str, object]] = []
    batch_size = max(1, int(args.train_batch_size))
    total_epochs = int(args.train_epochs)
    print(f"[agent train] using {len(train_paths)} images from split={args.train_split}", flush=True)

    controller.train()
    for epoch in range(1, total_epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        generator = torch.Generator()
        generator.manual_seed(int(args.seed) + epoch)
        order = torch.randperm(len(train_paths), generator=generator).tolist()
        losses = []
        psnrs = []
        started = time.perf_counter()
        for batch_idx, offset in enumerate(range(0, len(order), batch_size), start=1):
            batch_paths = [train_paths[index] for index in order[offset : offset + batch_size]]
            x_true, _ = load_batch(batch_paths, args.image_size, cdtype, device)
            noise_rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
            noise_rng.manual_seed(int(args.seed) + epoch * 1000 + offset)
            y = operator.measure(x_true, snr_db=args.snr_db, rng=noise_rng)
            with torch.no_grad():
                x0 = initializer.build(y, operator, cfg)
            rollout = AgentRollout(device)
            x_hat, _ = switcher.forward(
                x0,
                y,
                operator,
                mode="rl",
                controller=controller,
                rollout=rollout,
                x_true=x_true,
                deterministic=False,
                store_history=False,
            )
            stats = controller.update_policy(rollout, optimizer)
            losses.append(float(stats["loss"]))
            psnrs.append(float(compute_global_phase_psnr(x_hat.detach(), x_true)))
            if batch_idx == 1 or batch_idx % max(1, math.ceil(len(order) / batch_size / 10)) == 0:
                print(
                    f"[agent train] epoch {epoch:03d}/{total_epochs:03d} "
                    f"batch {batch_idx:04d} loss={stats['loss']:.5f} "
                    f"policy={stats['policy_loss']:.5f} value={stats['value_loss']:.5f} "
                    f"kl={stats['approx_kl']:.5f} clip={stats['clip_fraction']:.3f}",
                    flush=True,
                )
        row = {
            "epoch": float(epoch),
            "loss": float(mean(losses)) if losses else 0.0,
            "phase_psnr_db": float(mean(psnrs)) if psnrs else 0.0,
            "runtime_sec": float(time.perf_counter() - started),
        }
        if int(args.val_every) > 0 and (epoch == 1 or epoch % int(args.val_every) == 0 or epoch == total_epochs):
            row.update(
                evaluate_controller_subset(
                    args,
                    controller,
                    switcher,
                    operator,
                    cfg,
                    cdtype,
                    device,
                    max_samples=int(args.val_samples),
                )
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            row["peak_gpu_memory_allocated_mb"] = float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
            row["peak_gpu_memory_reserved_mb"] = float(torch.cuda.max_memory_reserved(device) / (1024.0**2))
        try:
            import psutil

            process = psutil.Process()
            row["process_rss_mb"] = float(process.memory_info().rss / (1024.0**2))
        except (ImportError, OSError):
            row["process_rss_mb"] = None
        history.append(row)
        print(
            f"[agent train] epoch {epoch:03d} done "
            f"loss={row['loss']:.5f} psnr={row['phase_psnr_db']:.2f}dB "
            f"val_psnr={row.get('val_phase_psnr_db', float('nan')):.2f}dB "
            f"t={row['runtime_sec']:.1f}s",
            flush=True,
        )
        save_epoch_checkpoint(args, controller, optimizer, checkpoint_path, cfg, agent_cfg, history)
        validation_rows = [item for item in history if item.get("val_phase_psnr_db") is not None]
        if validation_rows and row is max(validation_rows, key=lambda item: float(item["val_phase_psnr_db"])):
            best_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_best{checkpoint_path.suffix}")
            save_checkpoint(
                controller,
                optimizer,
                best_path,
                {
                    **build_checkpoint_metadata(args, cfg, agent_cfg, history),
                    "selected_as_best_epoch": int(epoch),
                    "selection_metric": "val_phase_psnr_db",
                    "selection_metric_value": float(row["val_phase_psnr_db"]),
                },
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


def write_action_trace_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_index",
        "step",
        "solver",
        "likelihood",
        "prior",
        "step_size",
        "admm_rho",
        "raar_beta",
        "prior_strength",
        "psnr",
        "canonical_loss",
        "active_loss",
        "reward",
        "nonfinite_rejected",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def finite_float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def finite_values(rows: list[dict[str, object]], key: str) -> list[float]:
    return [value for value in (finite_float(row.get(key)) for row in rows) if value is not None]


def summarize_actions(rows: list[dict[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {"num_actions": len(rows)}
    for key in ["solver", "likelihood", "prior"]:
        counts: dict[str, int] = {}
        for row in rows:
            value = str(row.get(key))
            counts[value] = counts.get(value, 0) + 1
        summary[f"{key}_counts"] = counts
    for key in ["step_size", "admm_rho", "raar_beta", "prior_strength", "reward"]:
        values = finite_values(rows, key)
        summary[f"{key}_mean"] = float(mean(values)) if values else None
        summary[f"{key}_std"] = float(pstdev(values)) if len(values) > 1 else 0.0
        summary[f"{key}_num_finite"] = len(values)
    summary["nonfinite_rejected_count"] = sum(1 for row in rows if str(row.get("nonfinite_rejected")).lower() == "true")
    return summary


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
        values = finite_values(rows, name)
        summary[f"{name}_mean"] = float(mean(values)) if values else None
        summary[f"{name}_std"] = float(pstdev(values)) if len(values) > 1 else 0.0
        summary[f"{name}_num_finite"] = len(values)
    invalid_psnr_indices = [
        int(row["sample_index"])
        for row in rows
        if row.get("sample_index") is not None and finite_float(row.get("phase_psnr_db")) is None
    ]
    summary["phase_psnr_db_num_invalid"] = len(invalid_psnr_indices)
    summary["phase_psnr_db_invalid_sample_indices"] = invalid_psnr_indices
    return summary


def evaluate(
    args: argparse.Namespace,
    controller: AgentController,
    switcher: AgenticCDPSwitcher,
    operator,
    masks: torch.Tensor,
    cfg: CDPConfig,
    agent_cfg: AgentRLConfig,
    cdtype: torch.dtype,
    device: torch.device,
    training_history: list[dict[str, object]],
    checkpoint_path: Path,
) -> None:
    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = list_images(Path(args.data_dir).expanduser(), args.split)
    selected_paths = image_paths[args.start_index : args.start_index + args.max_samples]
    if not selected_paths:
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

    controller.eval()
    batch_size = max(1, int(args.eval_batch_size))
    for offset in range(0, len(selected_paths), batch_size):
        batch_paths = selected_paths[offset : offset + batch_size]
        sample_start = int(args.start_index) + offset
        x_true_batch, gt_gray_batch = load_phase_batch(batch_paths, args.image_size, cdtype, device)
        y_batch = observe_cdp_batch(x_true_batch, operator, args.snr_db, int(args.seed) + sample_start)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tic = time.perf_counter()
        with torch.no_grad():
            x0_batch = initializer.build(y_batch, operator, cfg)
            x_hat_batch, _, actions = switcher.forward(
                x0_batch,
                y_batch,
                operator,
                mode="rl",
                controller=controller,
                rollout=None,
                x_true=x_true_batch,
                deterministic=not args.stochastic_eval_actions,
                store_history=False,
                return_actions=True,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        batch_runtime_sec = time.perf_counter() - tic

        for batch_index, image_path in enumerate(batch_paths):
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
                "image_path": image_path.as_posix(),
                "init_rel_error_phase_aligned": relative_error(x0, x_true, args.eps),
                "init_phase_psnr_db": compute_global_phase_psnr(x0, x_true),
                "init_measurement_residual": measurement_residual(x0, y, operator, args.eps),
                "rel_error_phase_aligned": relative_error(x_hat, x_true, args.eps),
                "phase_psnr_db": compute_global_phase_psnr(x_hat, x_true),
                "amplitude_error": amplitude_error(x_hat, x_true, args.eps),
                "measurement_residual": measurement_residual(x_hat, y, operator, args.eps),
                "runtime_sec": float(batch_runtime_sec / max(1, len(batch_paths))),
                "iterations": int(args.max_iters),
                "figure_path": None,
            }
            sample_actions = [{"sample_index": int(sample_index), **action} for action in actions]
            action_rows.extend(sample_actions)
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
                    title_prefix="B12 agentic selector",
                )
            rows.append(row)
            if args.save_reconstructions:
                recon_dir.mkdir(parents=True, exist_ok=True)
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
            print(
                f"[B12 eval] image {len(rows):04d}/{len(selected_paths):04d} "
                f"index={sample_index:06d} file={image_path.name} "
                f"PSNR={row['phase_psnr_db']:.2f}dB",
                flush=True,
            )

    action_trace_path = output_dir / "action_trace.csv"
    write_action_trace_csv(action_rows, action_trace_path)
    report = {
        "baseline_id": "B12",
        "baseline_name": "agentic_selector",
        "description": "PPO agent selecting CDP solvers, likelihoods, priors, and key hyperparameters per iteration.",
        "noise_model": f"snr_db={args.snr_db}",
        "pipeline": {
            "init": args.init,
            "solver": "agentic_selector",
            "likelihood": "agentic_selector",
            "prior": "agentic_selector",
            "paper_alignment": (
                "Agentic extension of the block framework: PPO selects among registered CDP solvers, "
                "likelihoods, priors, and continuous hyperparameters during reconstruction."
            ),
        },
        "config": asdict(cfg),
        "agent": {
            "config": asdict(agent_cfg),
            "solver_portfolio": list(args.solver_portfolio),
            "likelihood_portfolio": list(args.likelihood_portfolio),
            "prior_portfolio": list(args.prior_portfolio),
            "checkpoint": checkpoint_path.as_posix(),
            "stochastic_eval_actions": bool(args.stochastic_eval_actions),
            "training_history": training_history,
        },
        "dataset": {"path": args.data_dir, "split": args.split, "num_selected_images": len(selected_paths)},
        "mask_shape": list(masks.shape),
        "summary": summarize(rows),
        "action_summary": summarize_actions(action_rows),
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
    if args.action_seed is not None:
        torch.manual_seed(int(args.action_seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.action_seed))
    dtype, cdtype = get_dtypes(args.precision)
    cfg = build_config(args, device)
    agent_cfg = build_agent_config(args)
    operator, masks = make_operator(args.image_size, args.num_masks, args.seed, dtype, cdtype, device, args.mask_design)

    controller = AgentController(
        solver_names=list(args.solver_portfolio),
        likelihood_names=list(args.likelihood_portfolio),
        prior_names=list(args.prior_portfolio),
        hidden_dim=args.hidden_dim,
        config=agent_cfg,
        device=device,
    )
    switcher = AgenticCDPSwitcher(
        cfg=cfg,
        max_iter=args.max_iters,
        controller=controller,
        rl_config=agent_cfg,
        solver_names=list(args.solver_portfolio),
        likelihood_names=list(args.likelihood_portfolio),
        prior_names=list(args.prior_portfolio),
        eps=args.eps,
    )
    optimizer = torch.optim.Adam(controller.parameters(), lr=args.train_lr)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else Path(args.save_dir) / "controller.pt"
    loaded = False if args.retrain and not args.eval_only else maybe_load_checkpoint(controller, optimizer, checkpoint_path, device)
    history = []
    if args.eval_only and not loaded and not args.random_library_actions:
        raise FileNotFoundError(f"--eval-only requested but no compatible checkpoint was loaded from {checkpoint_path}.")
    if loaded:
        print(f"[B12] loaded controller checkpoint: {checkpoint_path}", flush=True)
    if args.eval_only:
        print("[B12] eval-only mode: skipping PPO training.", flush=True)
    else:
        if loaded:
            print("[B12] continuing PPO training from the loaded controller.", flush=True)
        elif args.retrain:
            print("[B12] --retrain set: training a fresh PPO controller.", flush=True)
        else:
            print("[B12] training PPO controller from scratch.", flush=True)
        history = train_controller(
            args,
            controller,
            switcher,
            optimizer,
            operator,
            cfg,
            agent_cfg,
            cdtype,
            device,
            checkpoint_path,
        )
        save_checkpoint(controller, optimizer, checkpoint_path, build_checkpoint_metadata(args, cfg, agent_cfg, history))
        runtimes = [float(item.get("runtime_sec", 0.0)) for item in history]
        validation_rows = [item for item in history if item.get("val_phase_psnr_db") is not None]
        best_row = max(validation_rows, key=lambda item: float(item["val_phase_psnr_db"])) if validation_rows else None
        write_json(
            {
                "epochs_completed": len(history),
                "total_training_time_sec": float(sum(runtimes)),
                "mean_time_per_epoch_sec": float(mean(runtimes)) if runtimes else 0.0,
                "best_validation_epoch": int(float(best_row["epoch"])) if best_row else None,
                "best_validation_phase_psnr_db": float(best_row["val_phase_psnr_db"]) if best_row else None,
                "peak_gpu_memory_allocated_mb": max(
                    (float(item.get("peak_gpu_memory_allocated_mb", 0.0)) for item in history), default=0.0
                ),
                "peak_gpu_memory_reserved_mb": max(
                    (float(item.get("peak_gpu_memory_reserved_mb", 0.0)) for item in history), default=0.0
                ),
                "peak_process_rss_mb": max(
                    (float(item["process_rss_mb"]) for item in history if item.get("process_rss_mb") is not None),
                    default=None,
                ),
            },
            Path(args.save_dir) / "training_summary.json",
        )
    evaluate(args, controller, switcher, operator, masks, cfg, agent_cfg, cdtype, device, history, checkpoint_path)


if __name__ == "__main__":
    main()
