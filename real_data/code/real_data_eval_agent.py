"""Evaluation of an APR policy on the held-out real CXIDB-175 frames.

By default the PPO controller trained on simulated phase-only FFHQ data
(real_data/checkpoints/B12_controller.pt) is evaluated zero-shot: no
retraining or fine-tuning, the exact B12 arguments, and the paper's evaluation
settings (stochastic actions, 600 iterations). A fine-tuned controller from
real_data_finetune_agent.py can be evaluated with --checkpoint; its library
(including an added RPI-style template) is read from the checkpoint metadata.

Only the physics is replaced (see real_data_setup.py, real_data_operator.py, real_data_object_model.py):
calibrated probe operator on a coarse object grid, object model (default real non-negative, i.e.
known flat phase; --object-model passive for the earlier |x| <= 1 model) with probe support, and
amplitude prior representation. Scalars are calibrated on training frames only. Scoring (v2,
real_data_common.register_and_score): magnitude PSNR/SSIM, phase error on glass, chrome/glass
ratio and complex NRMSE, after aligning the unrefined reference position.

Usage (from the repository root; defaults: bare-glass units, uniform start, real non-negative object):
    python real_data/code/real_data_eval_agent.py \
        --checkpoint real_data/runs/real_data_train_scratch/controller_best.pt \
        --out-dir real_data/runs/real_data_trained_scratch_realnonneg
"""
from __future__ import annotations

import argparse
import json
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
import real_data_object_model  # noqa: E402
import real_data_background_fidelity  # noqa: E402
import real_data_rpi_template  # noqa: E402,F401  (registers the RPI-style template)
from real_data_common import CALIB_DIR, SCORE_KEYS, register_and_score  # noqa: E402

DEFAULT_OUT = real_data_setup.ROOT / "real_data" / "runs" / "real_data_frozen_apr"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib-dir", type=Path, default=CALIB_DIR)
    parser.add_argument("--checkpoint", type=Path, default=real_data_setup.CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--frames", type=int, nargs="*", default=None, help="Default: all held-out frames.")
    parser.add_argument("--obj-downsample", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--a-max", type=float, default=1.0, help="Amplitude bound in bare-glass units.")
    parser.add_argument("--n-scale-frames", type=int, default=8, help="Training frames used for scalar calibration.")
    parser.add_argument("--units", default="glass", choices=["intensity", "glass"],
                        help="glass (default): bare-glass amplitude 1; intensity: mean intensity 1 (fails, ~5 dB).")
    parser.add_argument("--init", default="uniform", choices=["spectral", "uniform"],
                        help="uniform (default): constant object on the probe support; spectral: library truncated "
                             "spectral init (fails on this probe).")
    parser.add_argument("--object-model", default="real_nonneg", choices=list(real_data_object_model.CONSTRAINTS),
                        help="real_nonneg (default): known flat phase; passive: |x| <= 1, phase free.")
    parser.add_argument("--fixed-action", type=str, default=None,
                        help='Diagnostics: run one library action instead of the policy, e.g. '
                             '\'{"solver": "amplitude_flow", "likelihood": "amplitude", "prior": "none", "step_size": 0.5}\'.')
    parser.add_argument("--allowed-solvers", nargs="*", default=None,
                        help="Mask the policy's solver head to these templates (renormalized over them). "
                             "Projection templates (raar, admm) assume A^H A = I, which the real probe operator violates.")
    parser.add_argument("--unrolled-background", default="ignore", choices=["ignore", "aware"],
                        help="ignore (default): Unrolled RAF keeps the data term it was trained with "
                             "(subtract and clip); aware: background-aware data term. Selected on the baseline "
                             "tuning frames (calibration split): aware is 0.2 dB worse for both checkpoints.")
    parser.add_argument("--rpi-step-scale", type=float, default=None,
                        help="Learning rate of the rpi_adam action = scale * step control. Default: the "
                             "checkpoint's rpi_step_scale (1.0 for checkpoints without it).")
    parser.add_argument("--background-model", default="additive", choices=["additive", "subtract"],
                        help="additive: background kept in the fidelity, as in cdtools (default); "
                             "subtract: subtract and clip (first frozen evaluation).")
    parser.add_argument("--add-rpi-template", action="store_true",
                        help="Append the RPI-style template to the library (head row copied from amplitude flow).")
    parser.add_argument("--deterministic", action="store_true",
                        help="Diagnostic: most likely template/fidelity/prior and the mean of each continuous control "
                             "(the paper samples actions).")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Diagnostic: sample from sharpened distributions (logits / T, Beta concentrations / T); "
                             "1 = trained policy (paper protocol), -> 0 approaches --deterministic.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def measurement_residual(op, x: torch.Tensor, y: torch.Tensor) -> float:
    """Relative amplitude residual under the operator's measurement model (with background if attached)."""
    power = op.field(x).abs().square()
    b = op.background if op.background is not None else torch.zeros((), device=y.device, dtype=y.dtype)
    model, target = torch.sqrt(power + b), torch.sqrt((y + b).clamp_min(0.0))
    return float(torch.linalg.norm(model - target) / torch.linalg.norm(target))


def checkpoint_metadata(checkpoint: Path) -> dict:
    payload = torch.load(checkpoint, map_location="cpu")
    return payload.get("metadata", {}) if isinstance(payload, dict) else {}


def checkpoint_solvers(checkpoint: Path) -> list[str] | None:
    payload = torch.load(checkpoint, map_location="cpu")
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    solvers = metadata.get("solver_portfolio")
    return list(solvers) if solvers else None


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    setup = real_data_setup.prepare(args.calib_dir, args.obj_downsample, args.n_scale_frames, args.seed, args.device,
                               background_model=args.background_model)
    additive = args.background_model == "additive"
    frames = args.frames if args.frames else setup.split["heldout"]
    n_obj, n_det = setup.n_obj, setup.n_det
    print("calibration:", json.dumps({k: v for k, v in setup.calib_info.items() if k != "scale_frames"}), flush=True)

    fixed_action = json.loads(args.fixed_action) if args.fixed_action else None
    solvers = checkpoint_solvers(args.checkpoint) or ["raar", "admm", "amplitude_flow", "unrolled_raf"]
    if args.add_rpi_template and real_data_rpi_template.RPI_TEMPLATE not in solvers:
        solvers = [*solvers, real_data_rpi_template.RPI_TEMPLATE]
    meta = checkpoint_metadata(args.checkpoint)
    extra = []
    if meta.get("likelihood_portfolio"):
        extra += ["--likelihood-portfolio", *meta["likelihood_portfolio"]]
    if meta.get("prior_portfolio"):
        extra += ["--prior-portfolio", *meta["prior_portfolio"]]
    if meta.get("learned_action_checkpoint"):
        extra += ["--learned-action-checkpoint", meta["learned_action_checkpoint"]]
    if meta.get("reward") == "complex":
        print("checkpoint trained with the complex (paper) reward", flush=True)
    controller, switcher, cfg, _, _, device, dtype, cdtype = real_data_setup.build_agent(
        n_obj, args.iterations, args.seed, args.device, args.checkpoint, args.out_dir,
        extra_args=extra, solver_names=solvers, load=True,
    )
    controller.eval()
    real_data_setup.sharpen_policy(controller, args.temperature)
    if additive:
        real_data_background_fidelity.install(switcher)
        real_data_background_fidelity.install_unrolled(aware=args.unrolled_background == "aware")
    rpi_step_scale = args.rpi_step_scale if args.rpi_step_scale is not None else float(meta.get("rpi_step_scale", 1.0))
    real_data_rpi_template.set_step_scale(rpi_step_scale)
    print(f"unrolled_raf background: {args.unrolled_background}; rpi_adam step scale {rpi_step_scale}", flush=True)
    if args.allowed_solvers:
        real_data_setup.mask_solver_head(controller, args.allowed_solvers)
    patched = real_data_object_model.install(torch.as_tensor(setup.support_proj), a_max=args.a_max,
                                             constraint=args.object_model)
    print(f"object model {args.object_model} installed on {len(patched)} functions; library {controller.solver_names}",
          flush=True)

    rows = []
    for idx in frames:
        ref = setup.reference(idx)
        # units="intensity": mean(y) = 1 as in training (bare glass has amplitude g > 1);
        # units="glass": bare glass has amplitude 1, like the unit-modulus training objects.
        y_np, g2 = setup.normalize(setup.measured(idx), args.units)
        y = torch.as_tensor(y_np, dtype=dtype, device=device).reshape(1, 1, n_det, n_det)
        op = setup.operator(dtype, cdtype, device, g2=g2, with_background=additive)
        real_data_object_model.install(torch.as_tensor(setup.support_proj), a_max=args.a_max * g2**0.5)

        if device.type == "cuda":
            torch.cuda.synchronize()
        tic = time.perf_counter()
        with torch.no_grad():
            if args.init == "spectral":
                x0 = real_data_setup.truncated_spectral_on_object_grid(y, op, cfg)
            else:
                x0 = real_data_setup.uniform_init(setup, 1, g2**0.5, cdtype, device)
            x_hat, _, actions = switcher.forward(
                x0, y, op, mode="fixed" if fixed_action else "rl", controller=controller, rollout=None,
                x_true=None, deterministic=args.deterministic, fixed_action=fixed_action, store_history=False,
                return_actions=True,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        runtime = time.perf_counter() - tic

        est = x_hat[0].reshape(n_obj, n_obj).detach().cpu().numpy()
        init = x0[0].reshape(n_obj, n_obj).detach().cpu().numpy()
        scores = register_and_score(est, ref, setup.support_score)
        aligned = scores.pop("aligned")
        init_scores = register_and_score(init, ref, setup.support_score)
        init_scores.pop("aligned")
        residual = measurement_residual(op, x_hat, y)
        counts = {key: dict(Counter(a[key] for a in actions)) for key in ("solver", "likelihood", "prior")}
        np.savez_compressed(args.out_dir / f"frame_{idx:03d}.npz", estimate=aligned, reference=ref, support=setup.support_score)
        with open(args.out_dir / f"frame_{idx:03d}_actions.json", "w", encoding="utf-8") as fh:
            json.dump(actions, fh)
        row = {
            "frame": int(idx),
            "time_s": runtime,
            "measurement_residual": residual,
            **scores,
            "init_magnitude_psnr_db": init_scores["magnitude_psnr_db"],
            "init_complex_nrmse": init_scores["complex_nrmse"],
            "action_counts": counts,
        }
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "action_counts"}), flush=True)
        print("  actions:", json.dumps(counts), flush=True)

    metrics = (*SCORE_KEYS, "time_s", "init_magnitude_psnr_db")
    summary = {
        "scoring": "v2",
        "object_model": args.object_model,
        "unrolled_background": args.unrolled_background,
        "rpi_step_scale": rpi_step_scale,
        "policy": "deterministic" if args.deterministic else "stochastic",
        "temperature": args.temperature,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "calibration": setup.calib_info,
        "library": controller.solver_names,
        "patched_functions": patched,
        "ssim_definition": "mean SSIM map of the magnitude over the eroded probe support",
        "frames": rows,
        "mean": {m: float(np.mean([r[m] for r in rows])) for m in metrics},
        "std": {m: float(np.std([r[m] for r in rows])) for m in metrics},
    }
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("mean:", json.dumps(summary["mean"]), flush=True)


if __name__ == "__main__":
    main()
