"""Is the training reward aligned with the final reconstruction quality?

Training reward (Eq. 11, B12 settings): r_k = PSNR(x_{k+1}) - PSNR(x_k), plus 0.1 * PSNR at the last
step, with discount 0.95 and GAE lambda 0.95. With this discount an action is credited mostly for the
PSNR gain of the next ~20 iterations, whatever the rollout length. This script compares checkpoints of
one training run at the rollout length (what the reward sees) and at the evaluation budget (what we
want), on the training distribution (synthetic targets measured with the real probe and noise model)
and on the real validation frames. If later checkpoints win at the rollout length but lose at the
evaluation budget even on synthetic targets, the reward is misaligned with the goal; if they also win
on synthetic targets at the evaluation budget but lose on real frames, the gap is synthetic-to-real.

Usage (from the repository root):
    python real_data/code/real_data_reward_check.py --run real_data/runs/real_data_train_v3_h100 --epochs 0 2 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import real_data_setup  # noqa: E402
import real_data_background_fidelity  # noqa: E402
import real_data_object_model  # noqa: E402
import real_data_rpi_template  # noqa: E402
from real_data_common import register_and_score  # noqa: E402
from real_data_finetune_agent import simulate_counts  # noqa: E402
from real_data_synthetic_targets import make_target  # noqa: E402

ROOT = real_data_setup.ROOT


def magnitude_psnr_unaligned(x: np.ndarray, x_true: np.ndarray, sup: np.ndarray) -> float:
    e, r = np.abs(x[sup]), np.abs(x_true[sup])
    s = e @ r / max(e @ e, 1e-12)
    return float(10 * np.log10(r.max() ** 2 / np.mean((s * e - r) ** 2)))


def scaled_psnr_on(x: torch.Tensor, x_true: torch.Tensor, mask: torch.Tensor) -> tuple[float, float]:
    """PSNR (peak 1) and summed squared error of c x vs x* on `mask`, with c fitted on `mask`."""
    e, r = x[0, mask], x_true[0, mask].to(x.dtype)
    c = (e.conj() * r).sum() / e.abs().square().sum().clamp_min(1e-12)
    err = (c * e - r).abs().square()
    return float(10 * torch.log10(1.0 / err.mean().clamp_min(1e-12))), float(err.sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=ROOT / "real_data" / "runs" / "real_data_train_v3_h100")
    parser.add_argument("--epochs", type=int, nargs="+", default=[0, 2, 10], help="0 = untrained (epoch-0 init).")
    parser.add_argument("--budgets", type=int, nargs="+", default=None, help="Default: rollout length and 600.")
    parser.add_argument("--n-synthetic", type=int, default=12)
    parser.add_argument("--skip-real", action="store_true", help="Synthetic targets only.")
    parser.add_argument("--out", type=Path, default=None, help="Default: <run>/reward_check.json.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = json.loads((args.run / "train_config.json").read_text(encoding="utf-8"))
    tc = config["train_config"]
    budgets = args.budgets or sorted({int(tc["horizon"]), 600})
    setup = real_data_setup.prepare(device=args.device, background_model="additive")
    noise = config.get("noise_model", {})
    source = Path(str(noise.get("source", "")).split(" (")[0])
    if source.exists():
        model = json.loads(source.read_text(encoding="utf-8"))
        setup.noise_gain, setup.noise_floor = float(model["gain_a"]), float(model["floor_b"])
        setup.noise_table = ([r["intensity"] for r in model["bins"]], [r["variance"] for r in model["bins"]])

    def checkpoint(epoch: int) -> Path:
        if epoch == 0:
            return ROOT / "real_data" / "runs" / "real_data_train_v2_epoch0" / "controller_best.pt"
        return args.run / f"controller_epoch_{epoch:03d}.pt"

    meta = torch.load(checkpoint(args.epochs[-1]), map_location="cpu", weights_only=False)["metadata"]
    extra = ["--likelihood-portfolio", *meta["likelihood_portfolio"], "--prior-portfolio", *meta["prior_portfolio"],
             "--learned-action-checkpoint", meta["learned_action_checkpoint"]]
    controllers, switcher = {}, None
    for ep in args.epochs:
        c, sw, _, _, _, dev, dt, cdt = real_data_setup.build_agent(
            setup.n_obj, max(budgets), 0, args.device, checkpoint(ep), args.run, extra_args=extra,
            solver_names=meta["solver_portfolio"], load=True)
        c.eval()
        controllers[ep] = c
        switcher = switcher or sw
    real_data_background_fidelity.install(switcher)
    real_data_background_fidelity.install_unrolled(aware=meta.get("unrolled_background", "ignore") == "aware")
    real_data_object_model.install(torch.as_tensor(setup.support_proj), a_max=1.0, constraint="real_nonneg")
    real_data_object_model.install_reward("complex", torch.as_tensor(setup.support_proj))
    real_data_rpi_template.set_step_scale(float(meta.get("rpi_step_scale", 1.0)))
    op = setup.operator(dt, cdt, dev, with_background=True)
    n, sup = setup.n_obj, setup.support_score
    proj_mask = torch.as_tensor(setup.support_proj.reshape(-1), device=dev).bool()
    score_mask = torch.as_tensor(sup.reshape(-1), device=dev).bool() & proj_mask
    score_in_proj = score_mask[proj_mask]

    # Synthetic targets of the training distribution (flat phase, fine style), fixed seed.
    rng = np.random.default_rng(12345)
    gen = torch.Generator(device=dev)
    gen.manual_seed(12345)
    support = torch.as_tensor(setup.support_proj.reshape(1, -1), device=dev)
    synth = []
    for _ in range(args.n_synthetic):
        x = torch.as_tensor(make_target(n, rng, style=tc.get("target_style", "fine")).reshape(1, -1), device=dev)
        x = x.to(cdt) * support.to(x.real.dtype)
        y = (simulate_counts(setup, op, x, gen, clip=False) / setup.c2).to(dt)
        synth.append((x, y))
    real = []
    for idx in [] if args.skip_real else config["val_frames"]:
        y_np, _ = setup.normalize(setup.measured(idx), "glass")
        real.append((idx, torch.as_tensor(y_np, dtype=dt, device=dev).reshape(1, 1, setup.n_det, setup.n_det)))

    results = {"budgets": budgets, "epochs": args.epochs, "synthetic": {}, "real_validation": {}}
    for ep, controller in controllers.items():
        for k in budgets:
            switcher.max_iter = k
            reward_psnr, scaled_psnr, scales, mag_s, mag_r = [], [], [], [], []
            scaled_score, rim_share = [], []
            for i, (x_true, y) in enumerate(synth):
                torch.manual_seed(2000 + i)
                with torch.no_grad():
                    x_hat, _ = switcher.forward(real_data_setup.uniform_init(setup, 1, 1.0, cdt, dev), y, op, mode="rl",
                                                controller=controller, rollout=None, x_true=None, deterministic=False,
                                                store_history=False)
                reward_psnr.append(real_data_object_model.complex_psnr(x_hat, x_true))
                scaled_psnr.append(real_data_object_model.complex_scaled_psnr(x_hat, x_true))
                e, r = x_hat[0, support[0].bool()], x_true[0, support[0].bool()].to(x_hat.dtype)
                scales.append(float(((e.conj() * r).sum() / e.abs().square().sum()).abs()))  # brightness fix needed
                # Reward region (projection support) vs evaluation region (eroded support): where is the error?
                _, err_proj = scaled_psnr_on(x_hat, x_true, proj_mask)
                p_score, _ = scaled_psnr_on(x_hat, x_true, score_mask)
                e, r = x_hat[0, proj_mask], x_true[0, proj_mask].to(x_hat.dtype)
                c = (e.conj() * r).sum() / e.abs().square().sum()
                err = (c * e - r).abs().square()
                rim_share.append(float(err[~score_in_proj].sum()) / max(err_proj, 1e-12))
                scaled_score.append(p_score)
                mag_s.append(magnitude_psnr_unaligned(x_hat[0].reshape(n, n).cpu().numpy(),
                                                      x_true[0].reshape(n, n).cpu().numpy(), sup))
            for i, (idx, y) in enumerate(real):
                torch.manual_seed(3000 + i)
                with torch.no_grad():
                    x_hat, _ = switcher.forward(real_data_setup.uniform_init(setup, 1, 1.0, cdt, dev), y, op, mode="rl",
                                                controller=controller, rollout=None, x_true=None, deterministic=False,
                                                store_history=False)
                mag_r.append(register_and_score(x_hat[0].reshape(n, n).cpu().numpy(), setup.reference(idx), sup)
                             ["magnitude_psnr_db"])
            results["synthetic"][f"epoch {ep} / K={k}"] = {"reward_psnr": float(np.mean(reward_psnr)),
                                                            "reward_psnr_scaled": float(np.mean(scaled_psnr)),
                                                            "fitted_scale": [float(v) for v in scales],
                                                            "reward_psnr_scaled_eval_region": float(np.mean(scaled_score)),
                                                            "rim_error_share": [float(v) for v in rim_share],
                                                            "rim_pixel_share": float(1 - score_in_proj.float().mean()),
                                                            "magnitude_psnr": float(np.mean(mag_s)),
                                                            "per_image_magnitude": [float(v) for v in mag_s]}
            if real:
                results["real_validation"][f"epoch {ep} / K={k}"] = {"magnitude_psnr": float(np.mean(mag_r)),
                                                                      "per_frame": [float(v) for v in mag_r]}
            print(f"epoch {ep:2d}, K={k:4d}: synthetic reward-PSNR {np.mean(reward_psnr):6.2f}, scaled "
                  f"{np.mean(scaled_psnr):6.2f}, fitted scale {np.mean(scales):.3f} (range {min(scales):.3f}-"
                  f"{max(scales):.3f}), scaled on evaluation region {np.mean(scaled_score):6.2f}, rim share of error "
                  f"{np.mean(rim_share):.2f} (rim = {1 - float(score_in_proj.float().mean()):.2f} of the pixels), "
                  f"synthetic magnitude {np.mean(mag_s):6.2f} | real validation magnitude "
                  f"{np.mean(mag_r) if mag_r else float('nan'):6.2f}", flush=True)
    out = args.out or args.run / "reward_check.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
