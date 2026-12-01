"""Fine-tune the APR policy for the CXIDB-175 randomized-probe setting.

Starting from the B12 controller trained on simulated phase-only FFHQ data, PPO
fine-tuning adapts the policy to the calibrated real operator and to amplitude
objects. Everything else follows the original training (same PPO settings,
24-step training rollouts, rollouts shared across a batch).

Training data (never the held-out test frames):

* real   : scan frames of the calibration split, with the ptychographic reference as
           ground truth for the reward. A validation subset of these frames is kept
           out of fine-tuning and used for checkpoint selection.
* sim    : amplitude objects synthesized from natural images (FFHQ train split) and
           measured with the calibrated operator and a detector noise model
           (var = a * I + b) fitted on training frames.
* mixed  : both, alternating batches with probability --real-fraction.

The reward is the phase-aligned amplitude PSNR inside the probe support
(real_data_object_model.amplitude_psnr), replacing the wrapped-phase PSNR used for
phase-only objects. Optionally, the RPI-style preconditioned amplitude-flow
template is appended to the library (--add-rpi-template); its solver-head row is
initialized from the amplitude-flow row.

Evaluate the result on the held-out frames with real_data_eval_agent.py --checkpoint.

Usage (from the repository root):
    python real_data/code/real_data_finetune_agent.py
    python real_data/code/real_data_finetune_agent.py --add-rpi-template --out-dir real_data/runs/real_data_finetune_rpi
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
import torch.nn.functional as F
from PIL import Image

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import real_data_setup  # noqa: E402  (sets up sys.path for the repository)
import real_data_object_model  # noqa: E402
import real_data_background_fidelity  # noqa: E402
import real_data_rpi_template  # noqa: E402
from Agent.controller import AgentRollout  # noqa: E402
from baselines.common import list_images  # noqa: E402
from real_data_common import CALIB_DIR, register_and_score  # noqa: E402

DEFAULT_OUT = real_data_setup.ROOT / "real_data" / "runs" / "real_data_finetune"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib-dir", type=Path, default=CALIB_DIR)
    parser.add_argument("--checkpoint", type=Path, default=real_data_setup.CHECKPOINT, help="Controller to start from.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--source", default="mixed", choices=["real", "sim", "mixed"])
    parser.add_argument("--real-fraction", type=float, default=0.5, help="Probability of a real batch (mixed).")
    parser.add_argument("--add-rpi-template", action="store_true", help="Append the RPI template (one Adam step) to the library.")
    parser.add_argument("--background-model", default="additive", choices=["additive", "subtract"],
                        help="additive: background kept in the fidelity, as in cdtools (default).")
    parser.add_argument("--allowed-solvers", nargs="*", default=None,
                        help="Mask the solver head during fine-tuning and validation (default: full library).")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=24, help="Training rollout length (B12: 24).")
    parser.add_argument("--lr", type=float, default=3e-5, help="Adam learning rate (B12: 3e-5).")
    parser.add_argument("--n-val-frames", type=int, default=10, help="Calibration-split frames kept for validation.")
    parser.add_argument("--val-iterations", type=int, default=300)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--max-batches-per-epoch", type=int, default=None, help="Cap per epoch (smoke tests).")
    parser.add_argument("--sim-data-dir", type=Path, default=real_data_setup.ROOT / "data" / "ffhq256")
    parser.add_argument("--sim-split", default="train")
    parser.add_argument("--max-sim-images", type=int, default=2000)
    parser.add_argument("--sim-binary-prob", type=float, default=0.5,
                        help="Probability of a binary (chrome-on-glass-like) amplitude object.")
    parser.add_argument("--sim-min-transmission", type=float, default=0.02)
    parser.add_argument("--sim-phase-rad", type=float, default=0.3, help="Peak phase of the synthetic objects.")
    parser.add_argument("--a-max", type=float, default=1.0)
    parser.add_argument("--object-model", default="real_nonneg", choices=list(real_data_object_model.CONSTRAINTS),
                        help="real_nonneg (default): known flat phase; passive: |x| <= 1, phase free.")
    parser.add_argument("--obj-downsample", type=int, default=2)
    parser.add_argument("--n-scale-frames", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


# ------------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------------
class SimulatedAmplitudeObjects:
    """Amplitude (and weak phase) objects synthesized from natural images, on the object grid."""

    def __init__(self, args: argparse.Namespace, setup: real_data_setup.RealSetup, device: torch.device, cdtype):
        paths = list_images(args.sim_data_dir, args.sim_split)[: args.max_sim_images]
        if not paths:
            raise FileNotFoundError(f"No images in {args.sim_data_dir}/{args.sim_split}")
        self.paths = paths
        self.n = setup.n_obj
        self.support = torch.as_tensor(setup.support_proj.reshape(1, -1), device=device)
        self.device, self.cdtype = device, cdtype
        self.binary_prob = args.sim_binary_prob
        self.t_min = args.sim_min_transmission
        self.phase = args.sim_phase_rad
        self.rng = np.random.default_rng(args.seed + 1)

    def _load(self, path: Path) -> torch.Tensor:
        img = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        t = torch.as_tensor(img, device=self.device)[None, None]
        t = F.interpolate(t, size=(self.n, self.n), mode="bilinear", align_corners=False)[0, 0]
        k = int(self.rng.integers(4))
        t = torch.rot90(t, k, dims=(0, 1))
        return torch.flip(t, dims=(1,)) if self.rng.random() < 0.5 else t

    def sample(self, batch: int) -> torch.Tensor:
        objects = []
        for path in self.rng.choice(self.paths, size=batch, replace=False):
            img = self._load(path)
            if self.rng.random() < self.binary_prob:
                amp = torch.where(img > img.median(), torch.ones_like(img), torch.full_like(img, self.t_min))
                amp = F.avg_pool2d(amp[None, None], 3, stride=1, padding=1)[0, 0]  # finite edge width
            else:
                amp = self.t_min + (1.0 - self.t_min) * img
            phase = self.phase * (2.0 * img - 1.0)
            obj = amp * torch.exp(1j * phase)
            objects.append(obj.reshape(1, -1))
        x = torch.cat(objects, dim=0).to(self.cdtype)
        return x * self.support.to(x.real.dtype)


def simulate_counts(setup: real_data_setup.RealSetup, op, x: torch.Tensor, generator: torch.Generator, clip: bool) -> torch.Tensor:
    """Background-subtracted counts |A_glass x|^2 + noise: var = a I + b, or setup.noise_table (levels, variances).

    clip=False keeps negative values, like the real data under the additive background model.
    """
    intensity = setup.c2 * op.intensity(x).double()
    table = getattr(setup, "noise_table", None)
    if table is not None:  # measured variance per intensity level (real_data_noise_fit.py), interpolated
        levels = torch.as_tensor(table[0], dtype=intensity.dtype, device=intensity.device)
        variances = torch.as_tensor(table[1], dtype=intensity.dtype, device=intensity.device)
        idx = torch.searchsorted(levels, intensity.clamp(min=levels[0])).clamp(1, len(levels) - 1)
        x0, x1, v0, v1 = levels[idx - 1], levels[idx], variances[idx - 1], variances[idx]
        var = v0 + (v1 - v0) * (intensity.clamp(min=levels[0]) - x0) / (x1 - x0).clamp_min(1e-12)
        above = intensity > levels[-1]  # beyond the brightest level: linear model with the fitted gain
        var = torch.where(above, variances[-1] + setup.noise_gain * (intensity - levels[-1]), var)
        std = torch.sqrt(var.clamp_min(0.0))
    else:
        std = torch.sqrt(setup.noise_gain * intensity + setup.noise_floor)
    noise = torch.randn(intensity.shape, generator=generator, device=intensity.device, dtype=intensity.dtype)
    counts = intensity + std * noise
    return counts.clamp_min(0.0) if clip else counts


# ------------------------------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------------------------------
def save_checkpoint(path: Path, controller, optimizer, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"controller_state_dict": controller.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "metadata": metadata}, path)


def validate(setup, frames, controller, switcher, cfg, dtype, cdtype, device, iterations, seed) -> dict:
    controller.eval()
    old_max = switcher.max_iter
    switcher.max_iter = iterations
    psnrs, ssims, phases, counts = [], [], [], Counter()
    op = setup.operator(dtype, cdtype, device, with_background=setup.background_model == "additive")
    for i, idx in enumerate(frames):
        torch.manual_seed(seed + i)
        y_np, _ = setup.normalize(setup.measured(idx), "glass")
        y = torch.as_tensor(y_np, dtype=dtype, device=device).reshape(1, 1, setup.n_det, setup.n_det)
        with torch.no_grad():
            x0 = real_data_setup.uniform_init(setup, 1, 1.0, cdtype, device)
            x_hat, _, actions = switcher.forward(x0, y, op, mode="rl", controller=controller, rollout=None,
                                                 x_true=None, deterministic=False, store_history=False,
                                                 return_actions=True)
        scores = register_and_score(x_hat[0].reshape(setup.n_obj, setup.n_obj).cpu().numpy(), setup.reference(idx),
                                    setup.support_score)
        psnrs.append(scores["magnitude_psnr_db"])
        ssims.append(scores["magnitude_ssim"])
        phases.append(scores["phase_rms_glass_rad"])
        counts.update(a["solver"] for a in actions)
    switcher.max_iter = old_max
    controller.train()
    return {"val_magnitude_psnr_db": float(np.mean(psnrs)), "val_magnitude_ssim": float(np.mean(ssims)),
            "val_phase_rms_glass_rad": float(np.mean(phases)), "val_solver_counts": dict(counts)}


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    setup = real_data_setup.prepare(args.calib_dir, args.obj_downsample, args.n_scale_frames, args.seed, args.device,
                               background_model=args.background_model)
    additive = args.background_model == "additive"
    print("calibration:", json.dumps({k: v for k, v in setup.calib_info.items() if k != "scale_frames"}), flush=True)

    # Splits: held-out test frames are never touched; validation frames come from the calibration split.
    calib_frames = list(setup.split["train"])
    val_frames = sorted(rng.choice(calib_frames, size=args.n_val_frames, replace=False).tolist())
    train_frames = [f for f in calib_frames if f not in set(val_frames)]
    assert not set(train_frames + val_frames) & set(setup.split["heldout"])

    payload = torch.load(args.checkpoint, map_location="cpu")
    base_solvers = list(payload.get("metadata", {}).get("solver_portfolio", ["raar", "admm", "amplitude_flow", "unrolled_raf"]))
    solvers = base_solvers + ([real_data_rpi_template.RPI_TEMPLATE] if args.add_rpi_template and real_data_rpi_template.RPI_TEMPLATE not in base_solvers else [])

    controller, switcher, cfg, agent_cfg, runner_args, device, dtype, cdtype = real_data_setup.build_agent(
        setup.n_obj, args.horizon, args.seed, args.device, args.checkpoint, args.out_dir,
        solver_names=solvers, load=True,
    )
    if args.allowed_solvers:
        real_data_setup.mask_solver_head(controller, args.allowed_solvers)
    real_data_setup.make_logprob_consistent(controller)
    if additive:
        real_data_background_fidelity.install(switcher)
    real_data_object_model.install(torch.as_tensor(setup.support_proj), a_max=args.a_max,
                                   constraint=args.object_model)
    real_data_object_model.install_amplitude_reward(torch.as_tensor(setup.support_score))
    optimizer = torch.optim.Adam(controller.parameters(), lr=args.lr)
    op = setup.operator(dtype, cdtype, device, with_background=additive)
    sim = SimulatedAmplitudeObjects(args, setup, device, cdtype) if args.source in ("sim", "mixed") else None
    noise_gen = torch.Generator(device=device)
    noise_gen.manual_seed(args.seed)

    metadata_base = {
        "solver_portfolio": controller.solver_names,
        "likelihood_portfolio": controller.likelihood_names,
        "prior_portfolio": controller.prior_names,
        "base_checkpoint": str(args.checkpoint),
        "finetune_config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "calibration": setup.calib_info,
        "train_frames": train_frames,
        "val_frames": val_frames,
        "heldout_frames": setup.split["heldout"],
    }
    with open(args.out_dir / "finetune_config.json", "w", encoding="utf-8") as fh:
        json.dump(metadata_base, fh, indent=2)
    print(f"library {controller.solver_names}; {len(train_frames)} real training frames, "
          f"{len(val_frames)} validation frames; source={args.source}", flush=True)

    history = []
    if args.val_every > 0:
        row0 = {"epoch": 0, **validate(setup, val_frames, controller, switcher, cfg, dtype, cdtype, device,
                                       args.val_iterations, args.seed)}
        history.append(row0)
        print(f"[finetune] epoch 000 (start) val PSNR {row0['val_magnitude_psnr_db']:.2f} dB "
              f"SSIM {row0['val_magnitude_ssim']:.3f} solvers {row0['val_solver_counts']}", flush=True)
    best = history[0]["val_magnitude_psnr_db"] if history else -math.inf
    save_checkpoint(args.out_dir / "controller_best.pt", controller, optimizer, {**metadata_base, "epoch": 0})

    n_batches = max(1, math.ceil(len(train_frames) / args.batch_size))
    if args.source == "mixed":
        n_batches = int(round(n_batches / max(args.real_fraction, 1e-6)))
    if args.max_batches_per_epoch:
        n_batches = min(n_batches, args.max_batches_per_epoch)
    controller.train()
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        order = rng.permutation(train_frames).tolist()
        cursor, losses, rewards, sources = 0, [], [], Counter()
        for b in range(n_batches):
            use_real = args.source == "real" or (args.source == "mixed" and rng.random() < args.real_fraction)
            if use_real:
                if cursor + args.batch_size > len(order):
                    order, cursor = rng.permutation(train_frames).tolist(), 0
                idx = order[cursor : cursor + args.batch_size]
                cursor += args.batch_size
                y_np = np.stack([setup.normalize(setup.measured(i), "glass")[0] for i in idx])
                y = torch.as_tensor(y_np, dtype=dtype, device=device).reshape(len(idx), 1, setup.n_det, setup.n_det)
                x_true = torch.as_tensor(np.stack([setup.reference(i).reshape(-1) for i in idx]), dtype=cdtype, device=device)
            else:
                x_true = sim.sample(args.batch_size)
                counts = simulate_counts(setup, op, x_true, noise_gen, clip=not additive)
                y = (counts / setup.c2).to(dtype)
            sources["real" if use_real else "sim"] += 1
            x0 = real_data_setup.uniform_init(setup, y.shape[0], 1.0, cdtype, device)
            rollout = AgentRollout(device)
            with torch.no_grad():
                x_hat, _ = switcher.forward(x0, y, op, mode="rl", controller=controller, rollout=rollout,
                                            x_true=x_true, deterministic=False, store_history=False)
            stats = controller.update_policy(rollout, optimizer)
            losses.append(float(stats["loss"]))
            rewards.append(real_data_object_model.amplitude_psnr(x_hat, x_true))
            if b == 0 or (b + 1) % max(1, n_batches // 10) == 0:
                print(f"[finetune] epoch {epoch:03d} batch {b + 1:04d}/{n_batches} "
                      f"{'real' if use_real else 'sim '} loss={stats['loss']:.4f} kl={stats['approx_kl']:.4f} "
                      f"final amp-PSNR={rewards[-1]:.2f} dB", flush=True)
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "train_final_amplitude_psnr_db": float(np.mean(rewards)),
               "batches": dict(sources), "runtime_s": time.perf_counter() - started}
        if args.val_every > 0 and (epoch % args.val_every == 0 or epoch == args.epochs):
            row.update(validate(setup, val_frames, controller, switcher, cfg, dtype, cdtype, device,
                                args.val_iterations, args.seed))
        history.append(row)
        print(f"[finetune] epoch {epoch:03d} done: loss {row['loss']:.4f}, train amp-PSNR "
              f"{row['train_final_amplitude_psnr_db']:.2f} dB, val PSNR {row.get('val_magnitude_psnr_db', float('nan')):.2f} dB, "
              f"val solvers {row.get('val_solver_counts')}, {row['runtime_s']:.0f} s", flush=True)
        metadata = {**metadata_base, "epoch": epoch, "history": history}
        save_checkpoint(args.out_dir / f"controller_epoch_{epoch:03d}.pt", controller, optimizer, metadata)
        save_checkpoint(args.out_dir / "controller_latest.pt", controller, optimizer, metadata)
        if row.get("val_magnitude_psnr_db", -math.inf) > best:
            best = row["val_magnitude_psnr_db"]
            save_checkpoint(args.out_dir / "controller_best.pt", controller, optimizer,
                            {**metadata, "selected_as_best_epoch": epoch})
        with open(args.out_dir / "history.json", "w", encoding="utf-8") as fh:
            json.dump(history, fh, indent=2)
        keys = sorted({k for r in history for k, v in r.items() if not isinstance(v, dict)})
        with open(args.out_dir / "history.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(history)
    print(f"[finetune] best validation amplitude PSNR {best:.2f} dB -> {args.out_dir / 'controller_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
