"""Intermediate reconstructions of a stored APR rollout, for the video of the paper (read-only on the run folders).

A single-image run stores, for the APR rollout, the measurement, the masks and the action taken at every iteration
(discrete choices and continuous controls), but not the iterates. This script replays the stored actions from the
same initial estimate, checks that the PSNR of every iteration equals the stored one, and saves the display image of
the reconstruction at a set of iterations.

    python theory/code/video_snapshots.py                      (from the repository root, on the experiment server)
    ->  runs/single_image_updates_20261201/video_snapshots/<run>_<method>.npz

The local copy of this file is video/tools/server_video_snapshots.py in the manuscript folder.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_regret import (CHECKPOINT, COMMON_ARGS, INITIALIZER_REGISTRY, ROOT, Stepper,  # noqa: E402
                          resolve_device)

from Agent.controller import AgentController, AgentRLConfig  # noqa: E402
from Agent.runner import build_config, build_parser  # noqa: E402
from Agent.switcher import AgenticCDPSwitcher  # noqa: E402
from baselines.common import branch_aligned_phase_display  # noqa: E402
from core.operator_cdp import CDPOperator  # noqa: E402
from utils.common import get_dtypes  # noqa: E402
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr  # noqa: E402

OUT = ROOT / "runs" / "single_image_updates_20261201" / "video_snapshots"
N = 256
# (run folder under runs/single_image, method folder): the rollouts whose PSNR curves are drawn in Fig. 3
JOBS = [("nala_20260506_005106", "B12B"), ("00117_20260506_081832", "B12B")]
# iterations whose reconstruction is saved (0 = initial estimate): dense where the PSNR changes fast
SAVED = sorted(set(range(0, 101)) | set(range(102, 301, 2)) | set(range(305, 601, 5)))


def replay(run_name: str, method: str, device) -> None:
    run = ROOT / "runs" / "single_image" / run_name
    base = next(p for p in (run / "baseline_final").iterdir() if p.is_dir())
    folder = base / method
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    conf = report["config"]
    pay = torch.load(folder / "reconstructions" / "sample_000000.pt", map_location="cpu", weights_only=False)
    actions = pay["actions"]
    assert len(actions) == conf["max_iters"] == 600, (len(actions), conf["max_iters"])

    argv = [*COMMON_ARGS, "--num-masks", str(conf["num_masks"]), "--max-iters", str(conf["max_iters"]),
            "--init", conf["init"], "--init-bregman-divergence", conf["init_bregman_divergence"],
            "--init-bregman-tail", conf["init_bregman_tail"], "--init-bregman-keep-frac", str(conf["init_bregman_keep_frac"])]
    args = build_parser().parse_args(argv)
    dtype, cdtype = get_dtypes(args.precision)
    cfg = build_config(args, device)
    # the stored configuration and the rebuilt one must agree on everything that defines the solvers
    for key in ("step_size", "raar_beta", "admm_rho", "prior_strength", "prior_every", "tv_iters", "robust_delta", "eps",
                "init_power_iters", "init_truncated_kernel_size", "init_truncated_sigma", "learned_action_layers"):
        if hasattr(cfg, key):
            assert getattr(cfg, key) == conf[key], (key, getattr(cfg, key), conf[key])

    ckpt = torch.load(ROOT / CHECKPOINT, map_location=device, weights_only=False)
    saved = ckpt["metadata"]["agent_config"]
    agent_cfg = AgentRLConfig(**{f.name: saved[f.name] for f in fields(AgentRLConfig) if f.name in saved})
    masks = torch.load(folder / "operator_masks.pt", map_location=device, weights_only=False)
    masks = masks["masks"] if isinstance(masks, dict) else masks
    operator = CDPOperator(masks=masks, dtype=dtype, cdtype=cdtype, device=device, normalize=True)
    controller = AgentController(list(args.solver_portfolio), list(args.likelihood_portfolio), list(args.prior_portfolio),
                                 hidden_dim=args.hidden_dim, config=agent_cfg, device=device)
    controller.load_state_dict(ckpt["controller_state_dict"])
    controller.eval()
    sw = AgenticCDPSwitcher(cfg=cfg, max_iter=args.max_iters, controller=controller, rl_config=agent_cfg,
                            solver_names=list(args.solver_portfolio), likelihood_names=list(args.likelihood_portfolio),
                            prior_names=list(args.prior_portfolio), eps=args.eps)

    x_true, y = pay["x_true"].to(device), pay["y"].to(device)
    png = np.asarray(Image.open(run / "dataset" / "validation" / "sample_000000.png").convert("L"), dtype=np.uint8)
    gt_gray = torch.as_tensor(png.astype(np.float32).reshape(1, -1) / 255.0)

    def display(x):
        aligned = align_to_ground_truth(x.detach().cpu(), pay["x_true"])
        d = branch_aligned_phase_display(aligned, pay["x_true"], gt_gray, N).numpy()
        return np.clip(np.round(d * 255.0), 0, 255).astype(np.uint8)

    stepper = Stepper(sw, operator, y, x_true)
    tic = time.perf_counter()
    with torch.no_grad():
        x_k = INITIALIZER_REGISTRY.build(cfg.init).build(y, operator, cfg)
        psnr = [stepper.psnr(x_k)]
        frames, kept = [display(x_k)], [0]
        state, last = None, (None, None, None)
        for it, a in enumerate(actions):
            idx = (int(a["solver_idx"]), int(a["likelihood_idx"]), int(a["prior_idx"]))
            assert (sw.solver_names[idx[0]], sw.likelihood_names[idx[1]], sw.prior_names[idx[2]]) == (
                a["solver"], a["likelihood"], a["prior"]), (it, a)
            theta = {"step_size": float(a["step_size"]), "rho": float(a["admm_rho"]), "raar_beta": float(a["raar_beta"])}
            st, step_cfg = stepper.solver_step(x_k, state, last, idx[0], idx[1], theta)
            x_next, state = stepper.finish(x_k, st, step_cfg, idx[0], idx[2], float(a["prior_strength"]), it)
            x_k, last = x_next, idx
            psnr.append(stepper.psnr(x_k))
            if it + 1 in SAVED:
                frames.append(display(x_k))
                kept.append(it + 1)
    psnr = np.array(psnr)
    stored = np.array([float(a["psnr"]) for a in actions])
    diff = np.abs(psnr[1:] - stored)
    final_stored = float(compute_global_phase_psnr(pay["x_hat"], pay["x_true"]))
    print(f"[{run_name} {method}] init {psnr[0]:.4f} dB (stored {report['summary']['init_phase_psnr_db_mean']:.4f}), "
          f"final {psnr[-1]:.4f} dB (stored {final_stored:.4f}); max |PSNR - stored| over the iterations {diff.max():.2e} dB "
          f"at iteration {int(diff.argmax()) + 1}; max |x - stored x| {float((x_k.cpu() - pay['x_hat']).abs().max()):.2e}; "
          f"{time.perf_counter() - tic:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{run_name}_{method}.npz", frames=np.stack(frames), iterations=np.array(kept),
                        psnr=psnr, psnr_stored=stored, gt_png=png,
                        solver=np.array([a["solver"] for a in actions]), likelihood=np.array([a["likelihood"] for a in actions]),
                        prior=np.array([a["prior"] for a in actions]))
    (OUT / f"{run_name}_{method}.json").write_text(json.dumps({
        "run": run_name, "method": method, "init": conf["init"], "psnr_init": float(psnr[0]), "psnr_final": float(psnr[-1]),
        "psnr_final_stored": final_stored, "max_abs_psnr_difference_db": float(diff.max()),
        "iteration_of_max_difference": int(diff.argmax()) + 1, "saved_iterations": len(kept)}, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    opts = parser.parse_args()
    device = resolve_device(opts.device)
    for run_name, method in JOBS:
        replay(run_name, method, device)


if __name__ == "__main__":
    main()
