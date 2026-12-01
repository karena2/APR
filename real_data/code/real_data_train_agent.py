"""Train the APR policy from scratch for the CXIDB-175 physics, following the paper's formulation.

Formulation (unchanged from the paper): a decision at every iteration, action
d_k = (tau_k, g_k, p_k, theta_k); state = the 14 solver statistics (Eq. 9); auxiliary
variables reset when the template or fidelity changes (Eq. 7); factorized categorical +
Beta policy (Eq. 12); PPO + GAE (Eqs. 13-14) with the B12 hyperparameters and control
ranges; reward = PSNR gain + terminal PSNR (Eq. 11), with PSNR computed from
V(x) = dist^2(x, x*) as in Section 4. The only implementation fix is the consistent PPO
log-probability (real_data_setup.make_logprob_consistent).

What is specific to this data (allowed by the formulation):
* library: templates amplitude flow, RPI iteration (Adam, = cdtools RPI), Unrolled RAF;
  fidelity: background-aware amplitude (cdtools loss); priors: none, TV, DRUNet;
* forward model: calibrated probe, coarse object grid, background (real_data_operator.py);
* object model: passive amplitude object on the probe support (real_data_object_model.py);
* initialization: flat object on the support (as cdtools RPI and the real-data baselines);
* training objects: synthetic glass/chrome targets (real_data_synthetic_targets.py), optionally mixed
  with face-based amplitude objects, measured with the real probe, background, and fitted
  noise model. The test specimen is never used for training.

Checkpoint selection (--select-on): "synthetic" (default) uses a fixed set of synthetic targets of the
training distribution, so no frame of the scan is used; "real" uses 10 calibration frames, which overlap
the test frames on the specimen (every frame of this scan overlaps every other by >25%). Both are logged.
The 10 held-out test frames are only used afterwards by real_data_eval_agent.py --checkpoint.

--init-checkpoint starts from a trained controller instead of a fresh one (fine-tuning): its fidelity and
prior lists and its Unrolled RAF model are kept; --solvers may drop or add templates (rows are mapped by
name, new templates start from the amplitude-flow row). --real-fraction > 0 mixes batches of real
calibration frames (target: magnitude of the ptychographic reference); those runs see the specimen and
are an upper bound, not a test result.

Usage (from the repository root, torch-env):
    python real_data/code/real_data_train_agent.py
    python real_data/code/real_data_eval_agent.py --units glass --init uniform \
        --checkpoint real_data/runs/real_data_train_scratch/controller_best.pt \
        --out-dir real_data/runs/real_data_bg_trained_scratch
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import real_data_setup  # noqa: E402  (sets up sys.path for the repository)
import real_data_background_fidelity  # noqa: E402
import real_data_object_model  # noqa: E402
import real_data_rpi_template  # noqa: E402,F401  (registers rpi_adam)
from Agent.controller import AgentRollout  # noqa: E402
from real_data_common import CALIB_DIR  # noqa: E402
from real_data_finetune_agent import SimulatedAmplitudeObjects, save_checkpoint, simulate_counts, validate  # noqa: E402
from real_data_synthetic_targets import make_target  # noqa: E402

DEFAULT_OUT = real_data_setup.ROOT / "real_data" / "runs" / "real_data_train_scratch"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib-dir", type=Path, default=CALIB_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--init-checkpoint", type=Path, default=None,
                        help="Start from this controller (fine-tuning) instead of a fresh policy.")
    parser.add_argument("--solvers", nargs="+", default=None,
                        help="Default: amplitude_flow rpi_adam unrolled_raf (scratch) or the checkpoint's templates.")
    parser.add_argument("--likelihoods", nargs="+", default=None, help="Default: amplitude (scratch) or the checkpoint's.")
    parser.add_argument("--priors", nargs="+", default=None,
                        help="Default: none tv_legacy drunet_legacy (scratch) or the checkpoint's.")
    parser.add_argument("--unrolled-checkpoint", default=None,
                        help="Default: B8A_unrolled_raf_rebuttal.pt (scratch) or the checkpoint's Unrolled RAF model.")
    parser.add_argument("--object-model", default="real_nonneg", choices=list(real_data_object_model.CONSTRAINTS),
                        help="real_nonneg (default): known flat phase (real non-negative object up to the global "
                             "phase); passive: |x| <= 1, phase free (earlier runs).")
    parser.add_argument("--unrolled-background", default="ignore", choices=["ignore", "aware"],
                        help="ignore (default): Unrolled RAF keeps the data term it was trained with "
                             "(subtract and clip); aware: background-aware data term. Selected on the baseline "
                             "tuning frames (calibration split): aware is 0.2 dB worse for both checkpoints.")
    parser.add_argument("--rpi-step-scale", type=float, default=0.03,
                        help="Learning rate of the rpi_adam action = scale * step control (0.03 = tuned RPI rate).")
    parser.add_argument("--target-style", default="fine", choices=["fine", "coarse"],
                        help="fine (default): targets matched to the real star; coarse: the first training run.")
    parser.add_argument("--noise-model", type=Path,
                        default=real_data_setup.ROOT / "real_data" / "runs" / "real_data_calibration_noisefit"
                        / "noise_model.json",
                        help="Noise model fitted on frames left out of the calibration (real_data_noise_fit.py); "
                             "if missing, the model fitted on calibration frames is used.")
    parser.add_argument("--brightness-jitter", type=float, default=0.04,
                        help="Relative std of the per-object intensity scale (calibration frames: 4%%).")
    parser.add_argument("--reward", default="complex", choices=list(real_data_object_model.REWARDS),
                        help="complex: PSNR through V (paper, Section 4); complex_scaled: V with a fitted complex "
                             "scale (brightness-invariant, like the evaluation); amplitude: amplitude PSNR.")
    parser.add_argument("--reward-region", default="projection", choices=["projection", "scored"],
                        help="Pixels of the reward PSNR. projection: the whole projection support, whose weakly lit rim "
                             "(52%% of the pixels) carries ~78%% of the error; scored: the eroded support used by the "
                             "evaluation (real_data_reward_check.py: only this one tracks the evaluation).")
    parser.add_argument("--critic-warmup-batches", type=int, default=0,
                        help="Fine-tuning: before the first PPO update, refit the value head (linear, ridge) on the "
                             "discounted returns of this many rollouts of the starting policy; the policy is unchanged.")
    parser.add_argument("--real-fraction", type=float, default=0.0,
                        help="Probability that a batch is made of real calibration frames (upper-bound runs only).")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--samples-per-epoch", type=int, default=1024)
    parser.add_argument("--batch-size", default="96",
                        help="Training batch (images sharing one action sequence), or 'auto': the largest batch "
                             "whose rollout fits in --target-memory of the GPU, capped at --max-batch-size.")
    parser.add_argument("--target-memory", type=float, default=0.8, help="GPU memory fraction for --batch-size auto.")
    parser.add_argument("--max-batch-size", type=int, default=128, help="Cap for --batch-size auto (B12: 128).")
    parser.add_argument("--horizon", type=int, default=24, help="Training rollout length (B12: 24).")
    parser.add_argument("--lr", type=float, default=3e-5, help="Adam learning rate (B12: 3e-5).")
    parser.add_argument("--ffhq-fraction", type=float, default=0.0,
                        help="Fraction of training objects made from FFHQ faces (rest: synthetic targets).")
    parser.add_argument("--sim-data-dir", type=Path, default=real_data_setup.ROOT / "data" / "ffhq256")
    parser.add_argument("--n-val-frames", type=int, default=10, help="Calibration frames for validation.")
    parser.add_argument("--n-val-synthetic", type=int, default=16, help="Synthetic targets for validation.")
    parser.add_argument("--select-on", default="synthetic", choices=["synthetic", "real"],
                        help="Checkpoint selection: synthetic targets (no scan frame) or real calibration frames.")
    parser.add_argument("--val-iterations", type=int, default=600)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--max-batches-per-epoch", type=int, default=None, help="Cap per epoch (smoke tests).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


class TrainingObjects:
    """Synthetic glass/chrome targets, optionally mixed with face-based amplitude objects."""

    def __init__(self, args, setup, device, cdtype):
        self.rng = np.random.default_rng(args.seed + 7)
        self.n = setup.n_obj
        self.support = torch.as_tensor(setup.support_proj.reshape(1, -1), device=device)
        self.device, self.cdtype = device, cdtype
        self.ffhq_fraction = args.ffhq_fraction
        self.style = args.target_style
        self.jitter = args.brightness_jitter
        self.faces = None
        if args.ffhq_fraction > 0:
            ns = argparse.Namespace(sim_data_dir=args.sim_data_dir, sim_split="train", max_sim_images=2000,
                                    sim_binary_prob=0.5, sim_min_transmission=0.02, sim_phase_rad=0.0, seed=args.seed)
            self.faces = SimulatedAmplitudeObjects(ns, setup, device, cdtype)

    def sample(self, batch: int) -> tuple[torch.Tensor, int]:
        n_faces = int(self.rng.binomial(batch, self.ffhq_fraction)) if self.faces is not None else 0
        targets = [make_target(self.n, self.rng, style=self.style).reshape(1, -1) for _ in range(batch - n_faces)]
        x = torch.as_tensor(np.concatenate(targets), device=self.device).to(self.cdtype) if targets else None
        if n_faces:
            faces = self.faces.sample(n_faces)
            x = faces if x is None else torch.cat([x, faces], dim=0)
        x = x * self.support.to(x.real.dtype)
        if self.jitter > 0:  # per-frame intensity fluctuation (the object absorbs it: scale sqrt(w))
            w = torch.as_tensor(1.0 + self.jitter * self.rng.standard_normal(x.shape[0]), device=x.device).clamp(0.8, 1.2)
            x = x * w.sqrt().to(x.real.dtype).reshape(-1, 1)
        return x, n_faces


def magnitude_psnr_scaled(x: np.ndarray, x_true: np.ndarray, sup: np.ndarray) -> float:
    """Magnitude PSNR with a fitted real scale, no registration (synthetic targets are on the grid)."""
    e, r = np.abs(x[sup]), np.abs(x_true[sup])
    s = e @ r / max(e @ e, 1e-12)
    return float(10 * np.log10(r.max() ** 2 / max(np.mean((s * e - r) ** 2), 1e-12)))


def make_synthetic_val_set(setup, op, n: int, style: str, dtype, cdtype, device, seed: int = 12345) -> list:
    """Fixed synthetic validation targets (training distribution, no jitter) and their simulated measurements."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    support = torch.as_tensor(setup.support_proj.reshape(1, -1), device=device)
    items = []
    for _ in range(n):
        x = torch.as_tensor(make_target(setup.n_obj, rng, style=style).reshape(1, -1), device=device).to(cdtype)
        x = x * support.to(x.real.dtype)
        y = (simulate_counts(setup, op, x, gen, clip=False) / setup.c2).to(dtype)
        items.append((x, y))
    return items


def validate_synthetic(items: list, setup, op, controller, switcher, iterations: int, reward_fn, seed: int = 2000) -> dict:
    """Per-image rollouts on the synthetic validation set: magnitude PSNR (evaluation metric) and reward PSNR."""
    controller.eval()
    old_max = switcher.max_iter
    switcher.max_iter = iterations
    n, sup = setup.n_obj, setup.support_score
    mags, rewards = [], []
    for i, (x_true, y) in enumerate(items):
        torch.manual_seed(seed + i)
        with torch.no_grad():
            x_hat, _ = switcher.forward(real_data_setup.uniform_init(setup, 1, 1.0, x_true.dtype, x_true.device), y, op,
                                        mode="rl", controller=controller, rollout=None, x_true=None,
                                        deterministic=False, store_history=False)
        rewards.append(reward_fn(x_hat, x_true))
        mags.append(magnitude_psnr_scaled(x_hat[0].reshape(n, n).cpu().numpy(), x_true[0].reshape(n, n).cpu().numpy(), sup))
    switcher.max_iter = old_max
    controller.train()
    return {"val_synth_magnitude_psnr_db": float(np.mean(mags)), "val_synth_reward_psnr_db": float(np.mean(rewards)),
            "val_synth_per_image": [float(v) for v in mags]}


def discounted_returns(rollout: AgentRollout, discount: float) -> torch.Tensor:
    """Monte Carlo discounted returns of one rollout (one episode, terminal at the last step)."""
    out, g = [], 0.0
    for r in reversed(rollout.rewards):
        g = float(r) + discount * g
        out.append(g)
    return torch.tensor(out[::-1], dtype=torch.float64)


def warm_start_critic(controller, observations: torch.Tensor, returns: torch.Tensor, ridge: float = 1e-3) -> dict:
    """Refit the linear value head on frozen encoder features (ridge least squares); policy weights unchanged.

    A controller trained on another reward scale (B12: faces) starts with a value error that dominates the
    clipped PPO gradient and moves the shared encoder; refitting the head first removes that transient.
    """
    head = controller.policy.head_value
    with torch.no_grad():
        obs = observations.to(head.weight.device, head.weight.dtype)
        feat = controller.policy.encoder(obs).double()
        before = float((head(feat.to(head.weight.dtype)).squeeze(-1).double().cpu() - returns).square().mean())
        x = torch.cat([feat, torch.ones(feat.shape[0], 1, dtype=feat.dtype, device=feat.device)], dim=1)
        xtx = x.T @ x
        lam = ridge * float(torch.trace(xtx)) / xtx.shape[0]
        w = torch.linalg.solve(xtx + lam * torch.eye(xtx.shape[0], dtype=x.dtype, device=x.device),
                               x.T @ returns.to(x.device))
        head.weight.copy_(w[:-1].reshape(1, -1).to(head.weight.dtype))
        head.bias.copy_(w[-1:].to(head.bias.dtype))
        after = float((head(feat.to(head.weight.dtype)).squeeze(-1).double().cpu() - returns).square().mean())
    return {"mse_before": before, "mse_after": after, "returns_mean": float(returns.mean()),
            "returns_std": float(returns.std()), "n_steps": int(returns.numel())}


def auto_batch_size(args, setup, controller, switcher, op, objects, dtype, cdtype, device) -> int:
    """Largest batch whose worst-case rollout (DRUNet and Unrolled RAF steps) fits in target_memory of the GPU.

    The rollout runs without gradients and the PPO update only sees the 14 statistics per step, so the
    rollout dominates memory. Peak reserved memory is measured at two batch sizes and extrapolated linearly.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + 99)
    worst = [{"solver": s, "likelihood": controller.likelihood_names[0], "prior": p, "prior_strength": 0.01}
             for s in controller.solver_names for p in controller.prior_names]
    peaks, horizon = {}, switcher.max_iter
    switcher.max_iter = 2  # memory does not grow with the number of iterations (no history is stored)
    for b in (4, 12):
        x_true, _ = objects.sample(b)
        y = (simulate_counts(setup, op, x_true, gen, clip=False) / setup.c2).to(dtype)
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            x0 = real_data_setup.uniform_init(setup, b, 1.0, cdtype, device)
            for action in worst:
                switcher.forward(x0, y, op, mode="fixed", controller=controller, rollout=None, x_true=x_true,
                                 fixed_action=action, store_history=False)
        torch.cuda.synchronize(device)
        peaks[b] = torch.cuda.max_memory_reserved(device)
    switcher.max_iter = horizon
    # 1.25: RL rollouts measured ~25% above this fixed-action probe (batch 101 peaked at 22.4 GB on an RTX 3090).
    per_image = 1.25 * max((peaks[12] - peaks[4]) / 8, 1.0)
    fixed = max(peaks[4] - 4 * per_image, 0.0)
    total = torch.cuda.get_device_properties(device).total_memory
    free_other = total - torch.cuda.mem_get_info(device)[0] - torch.cuda.memory_reserved(device)  # other processes
    budget = args.target_memory * total - max(free_other, 0) - fixed
    batch = int(max(1, min(args.max_batch_size, budget // per_image)))
    torch.cuda.empty_cache()
    print(f"[train] auto batch: {per_image / 2**20:.0f} MB per image, {fixed / 2**30:.2f} GB fixed, "
          f"{max(free_other, 0) / 2**30:.2f} GB used by other processes -> batch {batch} "
          f"(~{(fixed + batch * per_image) / total:.0%} of {total / 2**30:.0f} GB)", flush=True)
    return batch


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    setup = real_data_setup.prepare(args.calib_dir, device=args.device, background_model="additive")
    calib = list(setup.split["train"])
    val_frames = sorted(rng.choice(calib, size=args.n_val_frames, replace=False).tolist())
    assert not set(val_frames) & set(setup.split["heldout"])

    init_meta = {}
    if args.init_checkpoint is not None:
        init_meta = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False).get("metadata", {})
    args.solvers = args.solvers or init_meta.get("solver_portfolio") or ["amplitude_flow", "rpi_adam", "unrolled_raf"]
    args.likelihoods = args.likelihoods or init_meta.get("likelihood_portfolio") or ["amplitude"]
    args.priors = args.priors or init_meta.get("prior_portfolio") or ["none", "tv_legacy", "drunet_legacy"]
    args.unrolled_checkpoint = args.unrolled_checkpoint or init_meta.get("learned_action_checkpoint") or (
        "real_data/checkpoints/B8A_unrolled_raf.pt" if args.init_checkpoint is not None  # B12's own model
        else "real_data/checkpoints/B8A_unrolled_raf_rebuttal.pt")
    extra = ["--likelihood-portfolio", *args.likelihoods, "--prior-portfolio", *args.priors,
             "--learned-action-checkpoint", args.unrolled_checkpoint]
    controller, switcher, cfg, agent_cfg, runner_args, device, dtype, cdtype = real_data_setup.build_agent(
        setup.n_obj, args.horizon, args.seed, args.device, args.init_checkpoint or real_data_setup.CHECKPOINT,
        args.out_dir, extra_args=extra, solver_names=args.solvers,
        load=args.init_checkpoint is not None)  # no init checkpoint: freshly initialized policy
    real_data_setup.make_logprob_consistent(controller)
    real_data_background_fidelity.install(switcher)
    real_data_background_fidelity.install_unrolled(aware=args.unrolled_background == "aware")
    real_data_rpi_template.set_step_scale(args.rpi_step_scale)
    noise_source = "calibration frames (real_data_setup.prepare)"
    if args.noise_model and Path(args.noise_model).exists():
        noise = json.loads(Path(args.noise_model).read_text(encoding="utf-8"))
        setup.noise_gain, setup.noise_floor = float(noise["gain_a"]), float(noise["floor_b"])
        levels = [r["intensity"] for r in noise["bins"]]
        setup.noise_table = (levels, [r["variance"] for r in noise["bins"]])
        noise_source = f"{args.noise_model} (per-level variance, {len(levels)} levels)"
    print(f"noise model: {noise_source}; linear part var = {setup.noise_gain:.2f} * I + {setup.noise_floor:.2f} counts",
          flush=True)
    real_data_object_model.install(torch.as_tensor(setup.support_proj), a_max=1.0, constraint=args.object_model)
    reward_region = setup.support_proj & setup.support_score if args.reward_region == "scored" else setup.support_proj
    real_data_object_model.install_reward(args.reward, torch.as_tensor(reward_region))
    optimizer = torch.optim.Adam(controller.parameters(), lr=args.lr)
    op = setup.operator(dtype, cdtype, device, with_background=True)
    objects = TrainingObjects(args, setup, device, cdtype)
    noise_gen = torch.Generator(device=device)
    noise_gen.manual_seed(args.seed)
    synth_val = make_synthetic_val_set(setup, op, args.n_val_synthetic, args.target_style, dtype, cdtype, device)
    train_frames = [f for f in calib if f not in set(val_frames)] if args.real_fraction > 0 else []
    reward_fn = real_data_object_model.REWARDS[args.reward]
    if str(args.batch_size).lower() == "auto":
        args.batch_size = (auto_batch_size(args, setup, controller, switcher, op, objects, dtype, cdtype, device)
                           if torch.cuda.is_available() and str(device).startswith("cuda") else 32)
    args.batch_size = int(args.batch_size)

    metadata_base = {
        "solver_portfolio": controller.solver_names,
        "likelihood_portfolio": controller.likelihood_names,
        "prior_portfolio": controller.prior_names,
        "learned_action_checkpoint": args.unrolled_checkpoint,
        "reward": args.reward,
        "object_model": args.object_model,
        "target_phase": "flat (global phase only)",
        "target_style": args.target_style,
        "unrolled_background": args.unrolled_background,
        "rpi_step_scale": args.rpi_step_scale,
        "noise_model": {"gain_a": setup.noise_gain, "floor_b": setup.noise_floor, "source": noise_source},
        "brightness_jitter": args.brightness_jitter,
        "trained_from_scratch": args.init_checkpoint is None,
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint is not None else None,
        "reward_region": args.reward_region,
        "reward_region_pixels": int(reward_region.sum()),
        "real_fraction": args.real_fraction,
        "real_train_frames": train_frames,
        "select_on": args.select_on,
        "n_val_synthetic": args.n_val_synthetic,
        "train_config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "agent_config": {k: getattr(agent_cfg, k) for k in vars(agent_cfg)},
        "calibration": setup.calib_info,
        "val_frames": val_frames,
        "heldout_frames": setup.split["heldout"],
    }
    (args.out_dir / "train_config.json").write_text(json.dumps(metadata_base, indent=2, default=str), encoding="utf-8")
    print(f"library: solvers {controller.solver_names}, fidelities {controller.likelihood_names}, "
          f"priors {controller.prior_names}; reward={args.reward} on the {args.reward_region} region "
          f"({int(reward_region.sum())} pixels); validation frames {val_frames}; "
          f"{args.n_val_synthetic} synthetic validation targets; selection on {args.select_on}; "
          f"{len(train_frames)} real training frames (fraction {args.real_fraction})", flush=True)
    select_key = "val_synth_magnitude_psnr_db" if args.select_on == "synthetic" else "val_magnitude_psnr_db"

    def run_validation() -> dict:
        row = validate(setup, val_frames, controller, switcher, cfg, dtype, cdtype, device, args.val_iterations,
                       args.seed)
        row.update(validate_synthetic(synth_val, setup, op, controller, switcher, args.val_iterations, reward_fn))
        return row

    history, best = [], -math.inf
    if args.val_every > 0:
        row0 = {"epoch": 0, **run_validation()}
        history.append(row0)
        best = row0[select_key]
        print(f"[train] epoch 000 ({'start' if args.init_checkpoint else 'random policy'}) val PSNR "
              f"{row0['val_magnitude_psnr_db']:.2f} dB SSIM {row0['val_magnitude_ssim']:.3f}, synthetic val PSNR "
              f"{row0['val_synth_magnitude_psnr_db']:.2f} dB, solvers {row0['val_solver_counts']}", flush=True)
    save_checkpoint(args.out_dir / "controller_best.pt", controller, optimizer, {**metadata_base, "epoch": 0})

    def make_batch():
        use_real = bool(train_frames) and rng.random() < args.real_fraction
        if use_real:
            idx = rng.choice(train_frames, size=min(args.batch_size, len(train_frames)), replace=False).tolist()
            y_np = np.stack([setup.normalize(setup.measured(i), "glass")[0] for i in idx])
            y = torch.as_tensor(y_np, dtype=dtype, device=device).reshape(len(idx), 1, setup.n_det, setup.n_det)
            # Target: magnitude of the ptychographic reference (flat-phase object model, magnitude evaluation).
            ref = np.stack([np.abs(setup.reference(i)).reshape(-1) for i in idx])
            return torch.as_tensor(ref, device=device).to(cdtype) * objects.support.to(dtype), y, True, 0
        x_true, n_faces = objects.sample(args.batch_size)
        y = (simulate_counts(setup, op, x_true, noise_gen, clip=False) / setup.c2).to(dtype)
        return x_true, y, False, n_faces

    if args.critic_warmup_batches > 0:
        observations, returns = [], []
        for _ in range(args.critic_warmup_batches):
            x_true, y, _, _ = make_batch()
            rollout = AgentRollout(device)
            with torch.no_grad():
                switcher.forward(real_data_setup.uniform_init(setup, y.shape[0], 1.0, cdtype, device), y, op, mode="rl",
                                 controller=controller, rollout=rollout, x_true=x_true, deterministic=False,
                                 store_history=False)
            observations.append(torch.stack(rollout.observations))
            returns.append(discounted_returns(rollout, controller.config.discount))
        fit = warm_start_critic(controller, torch.cat(observations), torch.cat(returns))
        metadata_base["critic_warm_start"] = fit
        print(f"[train] critic warm start on {args.critic_warmup_batches} rollouts: value MSE "
              f"{fit['mse_before']:.3f} -> {fit['mse_after']:.3f} (returns mean {fit['returns_mean']:.2f}, "
              f"std {fit['returns_std']:.2f})", flush=True)

    n_batches = max(1, math.ceil(args.samples_per_epoch / args.batch_size))
    if args.max_batches_per_epoch:
        n_batches = min(n_batches, args.max_batches_per_epoch)
    controller.train()
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        losses, finals, actions_seen, sources = [], [], Counter(), Counter()
        for b in range(n_batches):
            x_true, y, use_real, n_faces = make_batch()
            sources["real" if use_real else "synthetic"] += 1
            x0 = real_data_setup.uniform_init(setup, y.shape[0], 1.0, cdtype, device)
            rollout = AgentRollout(device)
            with torch.no_grad():
                x_hat, _ = switcher.forward(x0, y, op, mode="rl", controller=controller, rollout=rollout,
                                            x_true=x_true, deterministic=False, store_history=False)
            for a in rollout.actions:
                actions_seen[controller.solver_names[int(a["solver"])]] += 1
            stats = controller.update_policy(rollout, optimizer)
            losses.append(float(stats["loss"]))
            finals.append(reward_fn(x_hat, x_true))
            if b == 0 or (b + 1) % max(1, n_batches // 8) == 0:
                print(f"[train] epoch {epoch:03d} batch {b + 1:04d}/{n_batches} loss={stats['loss']:.4f} "
                      f"kl={stats['approx_kl']:.4f} final PSNR={finals[-1]:.2f} dB "
                      f"({'real' if use_real else 'synthetic'}, faces {n_faces})", flush=True)
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "train_final_psnr_db": float(np.mean(finals)),
               "train_solver_counts": dict(actions_seen), "runtime_s": time.perf_counter() - started,
               "batch_size": args.batch_size, "batch_sources": dict(sources),
               "gpu_peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0.0}
        if args.val_every > 0 and (epoch % args.val_every == 0 or epoch == args.epochs):
            row.update(run_validation())
        history.append(row)
        print(f"[train] epoch {epoch:03d} done: loss {row['loss']:.4f}, train PSNR {row['train_final_psnr_db']:.2f} dB, "
              f"val PSNR {row.get('val_magnitude_psnr_db', float('nan')):.2f} dB, synthetic val PSNR "
              f"{row.get('val_synth_magnitude_psnr_db', float('nan')):.2f} dB, "
              f"val solvers {row.get('val_solver_counts')}, {row['runtime_s']:.0f} s, "
              f"GPU peak {row['gpu_peak_reserved_gb']:.1f} GB", flush=True)
        metadata = {**metadata_base, "epoch": epoch, "history": history}
        save_checkpoint(args.out_dir / f"controller_epoch_{epoch:03d}.pt", controller, optimizer, metadata)
        save_checkpoint(args.out_dir / "controller_latest.pt", controller, optimizer, metadata)
        if row.get(select_key, -math.inf) > best:
            best = row[select_key]
            save_checkpoint(args.out_dir / "controller_best.pt", controller, optimizer,
                            {**metadata, "selected_as_best_epoch": epoch})
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        keys = sorted({k for r in history for k, v in r.items() if not isinstance(v, dict)})
        with open(args.out_dir / "history.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(history)
    print(f"[train] best {select_key} {best:.2f} dB -> {args.out_dir / 'controller_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
