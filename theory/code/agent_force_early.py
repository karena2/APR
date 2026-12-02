"""Policy-improvement test suggested by the advantage-gap analysis (reference condition).

The measured advantages of the trained policy are largest for the TV prior in the first ~50 iterations (prior head),
and the advantage gap over 50 steps vanishes after k = 50. This script runs the frozen policy with its discrete
choice partly forced during the first k_TV iterations only, and the unmodified policy afterwards:
  * prior:  the prior is forced to TV (solver, fidelity and continuous parameters from the policy);
  * combo:  the combination is forced to Unrolled RAF / robust / TV (continuous parameters from the policy).
Every variant uses the same seeds as the reference rollout (k_TV = 0 reproduces it), so differences are paired.

Usage: python theory/code/agent_force_early.py --images 20
Output: theory/runs/agent_force_early/image_XXX.json (PSNR trajectories of every variant)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_regret import (ROOT, Stepper, action_values, build, INITIALIZER_REGISTRY, list_images,  # noqa: E402
                          load_phase_batch, observe_cdp_batch, resolve_device)
from agent_advantage_gap import Ctx, observation  # noqa: E402

VARIANTS = [("policy", 0), ("prior", 10), ("prior", 30), ("prior", 50), ("prior", 100), ("combo", 10),
            ("combo", 30), ("combo", 50)]
OUT = ROOT / "theory" / "runs" / "agent_force_early"


def rollout(ctx, x0, cfg, seed, mode, k_tv, tv, combo):
    torch.manual_seed(seed)
    sw, stepper = ctx.sw, ctx.stepper
    x_k = x_prev = x0
    prev = {"step_size": float(cfg.step_size), "rho": float(cfg.admm_rho), "raar_beta": float(cfg.raar_beta),
            "prior_strength": float(cfg.prior_strength)}
    last, state = (None, None, None), None
    psnrs = [stepper.psnr(x0)]
    for it in range(sw.max_iter):
        obs_vec = observation(ctx, x_k, x_prev, last, prev, it)
        a = action_values(ctx.controller.select_action(obs_vec, deterministic=False))
        if it < k_tv:
            if mode == "prior":
                a["prior"] = tv
            elif mode == "combo":
                a["solver"], a["likelihood"], a["prior"] = combo
        st, step_cfg = stepper.solver_step(x_k, state, last, a["solver"], a["likelihood"], a)
        x_next, state = stepper.finish(x_k, st, step_cfg, a["solver"], a["prior"], a["prior_strength"], it)
        x_prev, x_k = x_k, x_next
        prev = {key: a[key] for key in prev}
        last = (a["solver"], a["likelihood"], a["prior"])
        psnrs.append(stepper.psnr(x_k))
    return psnrs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=20)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=OUT)
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(opts.device)
    args, cfg, cdtype, operator, controller, sw = build(device, "reference")
    tv = sw.prior_names.index("tv_legacy")
    combo = (sw.solver_names.index("unrolled_raf"), sw.likelihood_names.index("robust"), tv)
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    paths = list_images(ROOT / args.data_dir, args.split)[opts.start_index: opts.start_index + opts.images]
    for n, path in enumerate(paths):
        index = opts.start_index + n
        out_file = opts.out / f"image_{index:03d}.json"
        if out_file.exists():
            continue
        tic = time.perf_counter()
        x_true, _ = load_phase_batch([path], args.image_size, cdtype, device)
        y = observe_cdp_batch(x_true, operator, args.snr_db, int(args.seed) + index)
        res = {}
        with torch.no_grad():
            x0 = initializer.build(y, operator, cfg)
            ctx = Ctx(sw, controller, Stepper(sw, operator, y, x_true), cfg, y, operator, x_true, None)
            for mode, k_tv in VARIANTS:
                p = rollout(ctx, x0, cfg, int(args.seed) + 1000 + index, mode, k_tv, tv, combo)
                res[f"{mode}_{k_tv}"] = [round(v, 4) for v in p]
        out_file.write_text(json.dumps({"sample_index": index, "psnr": res}), encoding="utf-8")
        print(f"[force] image {index}: " + ", ".join(f"{k} {v[-1]:.2f}" for k, v in res.items())
              + f" ({time.perf_counter() - tic:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
