"""B14.A: TFPnP with its learned actor (Wei et al., ICML 2020 / JMLR 2022) for coded-diffraction phase retrieval.

Trains the policy of the official phase-retrieval task on this repository's forward model and data (see
baselines/tfpnp_learned_common.py for what is kept and what is adapted), then evaluates it with the protocol of the
other baselines (same images, masks, noise seeds, initializer and metric).

    # train at one snapshot, 30 dB, and evaluate on the 500 test images
    python baselines/B14A_tfpnp_learned.py --num-masks 1 --max-samples 500
    # evaluate a trained actor in another condition
    python baselines/B14A_tfpnp_learned.py --num-masks 1 --snr-db 25 --eval-only \
        --checkpoint runs/baselines/B14A_tfpnp_learned/checkpoint.pt --save-dir runs/baselines/B14A_tfpnp_learned_snr25
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines.common import (  # noqa: E402
    amplitude_error,
    list_images,
    load_phase_batch,
    load_phase_object,
    make_operator,
    measurement_residual,
    observe_cdp,
    relative_error,
    resolve_device,
)
from baselines.tfpnp_learned_common import (  # noqa: E402
    ACTION_RANGE,
    InexactADMMSolver,
    PhaseObjectDenoiser,
    TFPnPActor,
    TFPnPTrainer,
    TrainOptions,
    initial_observation,
    mask_channels_of,
    observation_channels,
    tfpnp_reconstruct,
)
from blocks.init import bregman_spectral as _bregman_spectral  # noqa: F401,E402
from blocks.init import truncated_spectral as _truncated_spectral  # noqa: F401,E402
from blocks.init.base import INITIALIZER_REGISTRY  # noqa: E402
from config.schema import CDPConfig  # noqa: E402
from utils.common import get_dtypes  # noqa: E402
from utils.io import write_json  # noqa: E402
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="B14 TFPnP with its learned actor for coded-diffraction phase retrieval.")
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "all"])
    parser.add_argument("--train-split", type=str, default="train", choices=["train", "validation", "all"])
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/B14A_tfpnp_learned")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default=1)
    parser.add_argument("--mask-design", type=str, default="uniform_phase", choices=["gaussian", "uniform_phase", "binary_j"])
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--eps", type=float, default=1e-8)
    # initializer (as B11A)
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
    # TFPnP (defaults of the official phase-retrieval task, except the batch, which is limited by the memory needed
    # to differentiate through DRUNet at 256 x 256)
    parser.add_argument("--max-episode-step", type=int, default=6)
    parser.add_argument("--action-pack", type=int, default=5)
    parser.add_argument("--env-batch", type=int, default=6)
    parser.add_argument("--rmsize", type=int, default=360)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--target-tau", type=float, default=0.001)
    parser.add_argument("--loop-penalty", type=float, default=0.05)
    parser.add_argument("--lambda-e", type=float, default=0.2)
    parser.add_argument("--train-steps", type=int, default=15000)
    parser.add_argument("--episode-train-times", type=int, default=10)
    parser.add_argument("--validate-interval", type=int, default=50)
    parser.add_argument("--lr-switch-step", type=int, default=10000)
    parser.add_argument("--max-train-samples", type=int, default=10000)
    parser.add_argument("--val-start-index", type=int, default=500, help="First validation image used to select the checkpoint.")
    parser.add_argument("--val-samples", type=int, default=10)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="Half precision inside DRUNet.")
    parser.add_argument("--drunet-pretrained", type=str, default="download")
    parser.add_argument("--resume", type=str, default="", help="training_latest.pt of an interrupted run.")
    # evaluation
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-max-episode-step", type=int, default=0, help="0: the value used for training.")
    parser.add_argument("--eval-stop", action=argparse.BooleanOptionalAction, default=True,
                        help="Let the policy stop the episode (as the official evaluator).")
    parser.add_argument("--save-reconstructions", action="store_true")
    return parser


def build_config(args: argparse.Namespace, device: torch.device) -> CDPConfig:
    return CDPConfig(
        init=args.init,
        solver="tfpnp_iadmm",
        likelihood="amplitude",
        prior="drunet",
        image_size=args.image_size,
        num_masks=args.num_masks,
        mask_type=args.mask_design,
        max_iters=int(args.max_episode_step) * int(args.action_pack),
        init_power_iters=args.init_power_iters,
        init_bregman_divergence=args.init_bregman_divergence,
        init_bregman_tail=args.init_bregman_tail,
        init_bregman_keep_frac=args.init_bregman_keep_frac,
        init_bregman_clip_quantile=args.init_bregman_clip_quantile,
        init_truncated_spectral_alpha=args.init_truncated_spectral_alpha,
        init_truncated_kernel_size=args.init_truncated_kernel_size,
        init_truncated_sigma=args.init_truncated_sigma,
        init_project=args.init_project,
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


def train_options(args: argparse.Namespace) -> TrainOptions:
    return TrainOptions(
        max_episode_step=args.max_episode_step, action_pack=args.action_pack, env_batch=args.env_batch, rmsize=args.rmsize,
        warmup=args.warmup, discount=args.discount, tau=args.target_tau, loop_penalty=args.loop_penalty,
        lambda_e=args.lambda_e, train_steps=args.train_steps, episode_train_times=args.episode_train_times,
        validate_interval=args.validate_interval, lr_switch_step=args.lr_switch_step,
    )


ACTOR_ARG_NAMES = ["num_masks", "image_size", "max_episode_step", "action_pack", "init", "mask_design", "snr_db"]


def write_rows_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = ["sample_index", "image_path", "init_rel_error_phase_aligned", "init_phase_psnr_db",
                  "init_measurement_residual", "rel_error_phase_aligned", "phase_psnr_db", "amplitude_error",
                  "measurement_residual", "runtime_sec", "iterations", "policy_steps", "stopped_early", "final_sigma",
                  "final_mu", "final_tau"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    names = ["init_rel_error_phase_aligned", "init_phase_psnr_db", "init_measurement_residual", "rel_error_phase_aligned",
             "phase_psnr_db", "amplitude_error", "measurement_residual", "runtime_sec", "iterations"]
    summary: dict[str, object] = {"num_samples": len(rows)}
    for name in names:
        values = [float(row[name]) for row in rows]
        summary[f"{name}_mean"] = float(mean(values))
        summary[f"{name}_std"] = float(pstdev(values)) if len(values) > 1 else 0.0
    summary["stopped_early_count"] = int(sum(1 for row in rows if bool(row["stopped_early"])))
    return summary


def main() -> None:
    args = build_parser().parse_args()
    device = resolve_device(args.device)
    dtype, cdtype = get_dtypes(args.precision)
    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else output_dir / "checkpoint.pt"

    training_condition = None
    if args.eval_only:  # the horizon of the actor is that of its training
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        training_condition = payload["actor_args"]
        if int(training_condition["num_masks"]) != int(args.num_masks):
            raise ValueError(f"The actor was trained with {training_condition['num_masks']} masks; its input depends on their number.")
        args.max_episode_step, args.action_pack = int(training_condition["max_episode_step"]), int(training_condition["action_pack"])

    cfg = build_config(args, device)
    operator, masks = make_operator(args.image_size, args.num_masks, args.seed, dtype, cdtype, device, args.mask_design)
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    denoiser = PhaseObjectDenoiser(device, pretrained=args.drunet_pretrained, amp=args.amp, eps=args.eps)
    solver = InexactADMMSolver(operator, denoiser, args.eps)
    actor = TFPnPActor(observation_channels(args.num_masks), args.action_pack).to(device)
    mask_channels = mask_channels_of(operator)

    def start(x_true: torch.Tensor, y: torch.Tensor):
        with torch.no_grad():
            x0 = initializer.build(y, operator, cfg)
            return x0, initial_observation(x_true, y, x0, operator, args.eps)

    learning: dict[str, object] = {"checkpoint": str(checkpoint_path), "training_condition": training_condition}
    if not args.eval_only:
        torch.manual_seed(args.seed)
        train_paths = list_images(Path(args.data_dir).expanduser(), args.train_split)
        if args.max_train_samples > 0:
            train_paths = train_paths[: args.max_train_samples]
        order_rng = torch.Generator().manual_seed(int(args.seed) + 1)
        noise_rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
        noise_rng.manual_seed(int(args.seed) + 2)
        queue: list[int] = []

        def sample_batch():
            nonlocal queue
            if len(queue) < args.env_batch:
                queue = torch.randperm(len(train_paths), generator=order_rng).tolist()
            paths, queue = [train_paths[i] for i in queue[: args.env_batch]], queue[args.env_batch:]
            x_true, _ = load_phase_batch(paths, args.image_size, cdtype, device)
            y = operator.measure(x_true, snr_db=args.snr_db, rng=noise_rng)
            return start(x_true, y)[1]

        val_paths = list_images(Path(args.data_dir).expanduser(), args.split)[args.val_start_index: args.val_start_index + args.val_samples]
        val_data = []
        for offset, path in enumerate(val_paths):
            x_true, _ = load_phase_object(path, args.image_size, cdtype, device)
            val_data.append((x_true, observe_cdp(x_true, operator, args.snr_db, args.seed + args.val_start_index + offset)))

        def validate(policy) -> float:
            values = []
            for x_true, y in val_data:
                _, psnrs, _ = tfpnp_reconstruct(policy, solver, start(x_true, y)[1], mask_channels, args.max_episode_step)
                values.append(psnrs[-1])
            return float(mean(values))

        options = train_options(args)
        trainer = TFPnPTrainer(options, actor, solver, mask_channels, sample_batch, validate, output_dir, device,
                               log=lambda text: print(text, flush=True))
        if args.resume:
            trainer.resume(Path(args.resume))
        print(f"[B14.A] training on {len(train_paths)} images, {len(val_data)} validation images, "
              f"initial validation PSNR {mean(compute_global_phase_psnr(start(x, y)[0], x) for x, y in val_data):.2f} dB", flush=True)
        tic = time.perf_counter()
        history = trainer.train()
        best = torch.load(output_dir / "training_best.pt", map_location=device, weights_only=False)
        actor.load_state_dict(best["actor"])
        torch.save({"actor": actor.state_dict(), "actor_args": {name: getattr(args, name) for name in ACTOR_ARG_NAMES},
                    "action_range": {k: dict(v) for k, v in ACTION_RANGE.items()}, "train_options": asdict(options),
                    "best_val_psnr": best["best_psnr"], "selected_step": best["step"], "history": history}, checkpoint_path)
        learning.update({"train_options": asdict(options), "train_images": len(train_paths), "train_split": args.train_split,
                         "validation_images": [p.as_posix() for p in val_paths], "best_val_psnr": best["best_psnr"],
                         "selected_step": best["step"], "training_hours": (time.perf_counter() - tic) / 3600.0,
                         "training_condition": {name: getattr(args, name) for name in ACTOR_ARG_NAMES}})
    else:
        actor.load_state_dict(payload["actor"])
        learning.update({"train_options": payload.get("train_options"), "best_val_psnr": payload.get("best_val_psnr"),
                         "selected_step": payload.get("selected_step")})

    # ---- evaluation with the protocol of the other baselines ----------------------------------------------------
    image_paths = list_images(Path(args.data_dir).expanduser(), args.split)[args.start_index: args.start_index + args.max_samples]
    if not image_paths:
        raise ValueError("No samples selected.")
    max_decisions = int(args.eval_max_episode_step) or int(args.max_episode_step)
    recon_dir = output_dir / "reconstructions"
    if args.save_reconstructions:
        recon_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for sample_index, image_path in enumerate(image_paths, start=args.start_index):
        x_true, _ = load_phase_object(image_path, args.image_size, cdtype, device)
        y = observe_cdp(x_true, operator, args.snr_db, args.seed + sample_index)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tic = time.perf_counter()
        x0, ob = start(x_true, y)
        x_hat, psnrs, trace = tfpnp_reconstruct(actor, solver, ob, mask_channels, max_decisions, allow_stop=args.eval_stop)
        if device.type == "cuda":
            torch.cuda.synchronize()
        runtime_sec = time.perf_counter() - tic
        x0_aligned, x_hat_aligned = align_to_ground_truth(x0, x_true), align_to_ground_truth(x_hat, x_true)
        last = trace[-1]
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
            "iterations": int(len(trace) * args.action_pack),
            "policy_steps": int(len(trace)),
            "stopped_early": bool(len(trace) < max_decisions),
            "final_sigma": float(last["sigma_d"][-1]),
            "final_mu": float(last["mu"][-1]),
            "final_tau": float(last["tau"][-1]),
            "psnr_per_decision": psnrs,
            "policy_trace": trace,
        }
        rows.append(row)
        if args.save_reconstructions:
            torch.save({"x_true": x_true.cpu(), "x0": x0.cpu(), "x_hat": x_hat.cpu(), "y": y.cpu(), "metrics": row},
                       recon_dir / f"sample_{sample_index:06d}.pt")
        print(f"[B14.A] {sample_index:06d} PSNR={row['phase_psnr_db']:.2f}dB (init {row['init_phase_psnr_db']:.2f}) "
              f"iters={row['iterations']} sigma={row['final_sigma']:.3f} mu={row['final_mu']:.3f} tau={row['final_tau']:.3f}", flush=True)

    config = asdict(cfg)
    config.update({"max_episode_step": int(args.max_episode_step), "action_pack": int(args.action_pack),
                   "eval_max_episode_step": max_decisions, "eval_stop": bool(args.eval_stop), "policy_variant": "learned_actor",
                   "denoiser": "drunet_gray_real_imag", "action_range": {k: dict(v) for k, v in ACTION_RANGE.items()}})
    report = {
        "baseline_id": "B14.A",
        "baseline_name": "tfpnp_learned",
        "description": "TFPnP with its learned actor (inexact PnP-ADMM, actor-critic training of the official code) "
                       "for noisy coded-diffraction phase retrieval of phase objects.",
        "noise_model": f"snr_db={args.snr_db}",
        "pipeline": {"init": cfg.init, "solver": "inexact_pnp_admm", "likelihood": "amplitude", "prior": "drunet",
                     "policy": "learned_actor",
                     "paper_alignment": "Solver, policy and critic networks, reward and training algorithm follow the official "
                                        "phase-retrieval task. Adapted to this benchmark: CDP operator and noise model, "
                                        "spectral initializer, phase PSNR, and DRUNet applied to the real and imaginary parts "
                                        "followed by the projection onto unit-modulus objects."},
        "paper_reference": {"title": "Tuning-free Plug-and-Play Proximal Algorithm for Inverse Imaging Problems",
                            "venue": "ICML 2020; JMLR 2022", "official_code": "https://github.com/Vandermode/TFPnP"},
        "config": config,
        "learning": learning,
        "dataset": {"path": args.data_dir, "split": args.split, "num_selected_images": len(image_paths)},
        "mask_shape": list(masks.shape),
        "summary": summarize(rows),
        "rows": rows,
    }
    write_json(report, output_dir / "report.json")
    write_rows_csv(rows, output_dir / "per_sample.csv")
    torch.save({"masks": masks.cpu(), "config": config}, output_dir / "operator_masks.pt")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
