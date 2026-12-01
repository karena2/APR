"""Tune the spectral initialization for the real CXIDB-175 forward model.

Only calibration frames are used (never the held-out test frames). Each candidate
initializer is scored against the ptychographic reference (amplitude PSNR, SSIM,
complex NRMSE inside the probe support). The best candidates can also be scored
by the result they lead to after a fixed number of amplitude-flow iterations
(--downstream-iters), since a good start is only useful if the solver can use it.

Candidates (all on the coarse object grid, passive amplitude object, background model):

* uniform     constant object on the probe support (the RPI default; reference start)
* truncated   library truncated spectral weights min(y, alpha * mean(y))
* bregman     library Bregman-score weights (divergence, keep fraction)
* wmc         library weighted maximal-correlation weights (upper tail, keep fraction)

Shared settings swept: power iterations, Gaussian smoothing (sigma = 0 disables it),
amplitude-projection refinement iterations, and an optional preconditioning of the power
iteration by the local probe power D ~ diag(A^H A): the eigenvector of
D^-1/2 A^H W A D^-1/2 is computed and mapped back by D^-1/2, which compensates the
strongly non-uniform illumination of the speckled probe.

Usage (from the repository root, torch-env):
    python real_data/code/real_data_init_sweep.py                         # init quality only
    python real_data/code/real_data_init_sweep.py --downstream-iters 600   # + amplitude flow from the top configs
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import real_data_setup  # noqa: E402  (sets up sys.path for the repository)
import real_data_background_fidelity  # noqa: E402
import real_data_object_model  # noqa: E402
import real_data_rpi_template  # noqa: E402,F401
import blocks.init.bregman_spectral as bregman_init  # noqa: E402
import blocks.init.truncated_spectral as ts  # noqa: E402
from real_data_common import CALIB_DIR, register_and_score  # noqa: E402

DEFAULT_OUT = real_data_setup.ROOT / "real_data" / "runs" / "real_data_init_sweep"
AF_ACTION = {"solver": "amplitude_flow", "likelihood": "amplitude", "prior": "none", "step_size": 1.0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib-dir", type=Path, default=CALIB_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-frames", type=int, default=20, help="Calibration frames used for tuning.")
    parser.add_argument("--grid", default="quick", choices=["quick", "full"])
    parser.add_argument("--max-configs", type=int, default=None, help="Cap the number of configs (smoke tests).")
    parser.add_argument("--downstream-iters", type=int, default=0,
                        help="If > 0, run amplitude flow for this many iterations from the top configs.")
    parser.add_argument("--downstream-top", type=int, default=4, help="Configs (by init PSNR) used downstream.")
    parser.add_argument("--background-model", default="additive", choices=["additive", "subtract"])
    parser.add_argument("--seed", type=int, default=1, help="Seed for choosing the tuning frames.")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def candidate_configs(grid: str) -> list[dict]:
    configs = [{"method": "uniform"}]
    if grid == "quick":
        alphas, powers, sigmas, refines, preconds = (1.0, 3.0), (100,), (0.0, 1.25, 3.0), (0, 25, 100), (False, True)
        bregman_keeps, divergences, wmc_keeps = (0.25, 0.5), ("l2", "kl"), (0.25, 0.5)
    else:
        alphas, powers, sigmas, refines, preconds = (1.0, 2.0, 3.0, 5.0), (25, 100, 300), (0.0, 1.25, 3.0), (0, 25, 100, 300), (False, True)
        bregman_keeps, divergences, wmc_keeps = (0.1, 0.25, 0.5), ("l2", "kl"), (0.1, 0.25, 0.5)
    for a, p, s, r, c in itertools.product(alphas, powers, sigmas, refines, preconds):
        configs.append({"method": "truncated", "alpha": a, "power_iters": p, "sigma": s, "refine_iters": r, "precond": c})
    for k, d, c in itertools.product(bregman_keeps, divergences, preconds):
        configs.append({"method": "bregman", "keep_frac": k, "divergence": d, "power_iters": 100, "sigma": 1.25,
                        "refine_iters": 25, "precond": c})
    for k, c in itertools.product(wmc_keeps, preconds):
        configs.append({"method": "wmc", "keep_frac": k, "power_iters": 100, "sigma": 1.25, "refine_iters": 25,
                        "precond": c})
    return configs


def config_name(c: dict) -> str:
    return "uniform" if c["method"] == "uniform" else ",".join(f"{k}={v}" for k, v in c.items())


def probe_power_diag(op) -> torch.Tensor:
    """D ~ diag(A^H A): block-averaged probe power on the object grid (normalized to mean 1 on positive pixels)."""
    power = op.probe.abs().square().real.reshape(1, 1, op.n_det, op.n_det)
    d = torch.nn.functional.avg_pool2d(power, op.upsample).reshape(1, -1)
    d = d / d[d > 0].mean()
    return d.clamp_min(0.05)


def spectral_init(y: torch.Tensor, op, cfg, c: dict, support: torch.Tensor) -> torch.Tensor:
    bsz, n, eps = y.shape[0], op.n, float(cfg.eps)
    if c["method"] == "uniform":
        return support.reshape(1, -1).to(op.cdtype).repeat(bsz, 1)
    if c["method"] == "truncated":
        w = ts._truncated_intensity_weights(y, float(c["alpha"]), eps)
    elif c["method"] == "bregman":
        w = bregman_init._bregman_spectral_weights(
            y, replace(cfg, init_bregman_keep_frac=c["keep_frac"], init_bregman_divergence=c["divergence"]))
    else:
        w = bregman_init._weighted_maxcorr_weights(
            y, replace(cfg, init_bregman_keep_frac=c["keep_frac"], init_bregman_tail="upper"))
    d_inv_sqrt = probe_power_diag(op).rsqrt().to(op.cdtype) if c["precond"] else None
    kernel = ts._gaussian_kernel2d(5, float(c["sigma"]), op.dtype, y.device) if c["sigma"] > 0 else None
    x = ts._complex_randn((bsz, n * n), generator=ts._make_generator(int(cfg.seed), y.device),
                          dtype=op.dtype, cdtype=op.cdtype, device=y.device)
    x = ts._normalize_batch_vectors(x, eps)
    for _ in range(int(c["power_iters"])):
        v = x * d_inv_sqrt if d_inv_sqrt is not None else x
        v = op.field_adjoint(w.to(op.cdtype) * op.field(v))
        x = v * d_inv_sqrt if d_inv_sqrt is not None else v
        if kernel is not None:
            x = ts._apply_gaussian_filter_complex(x.reshape(bsz, 1, n, n), kernel).reshape(bsz, -1)
        x = ts._normalize_batch_vectors(x, eps)
    if d_inv_sqrt is not None:
        x = x * d_inv_sqrt
    energy_y = y.clamp_min(0.0).reshape(bsz, -1).sum(dim=1, keepdim=True)
    energy_x = op.intensity(x).reshape(bsz, -1).sum(dim=1, keepdim=True).clamp_min(eps)
    x = x * torch.sqrt(energy_y / energy_x).to(op.cdtype)
    x = ts._project_unit_modulus(x, eps)  # patched to the passive-object projection
    if c["refine_iters"] > 0:
        x = ts._amplitude_projection_refine(x, y, op, int(c["refine_iters"]), eps)
    return x


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    setup = real_data_setup.prepare(args.calib_dir, device=args.device, background_model=args.background_model)
    additive = args.background_model == "additive"
    frames = sorted(rng.choice(setup.split["train"], size=args.n_frames, replace=False).tolist())
    assert not set(frames) & set(setup.split["heldout"])

    controller, switcher, cfg, _, _, device, dtype, cdtype = real_data_setup.build_agent(
        setup.n_obj, max(args.downstream_iters, 1), 0, args.device, real_data_setup.CHECKPOINT, args.out_dir)
    if additive:
        real_data_background_fidelity.install(switcher)
    real_data_object_model.install(torch.as_tensor(setup.support_proj), a_max=1.0)
    support = torch.as_tensor(setup.support_proj, device=device)
    op = setup.operator(dtype, cdtype, device, g2=1.0, with_background=additive)

    problems = []
    for idx in frames:
        y_np, _ = setup.normalize(setup.measured(idx), "glass")
        problems.append((idx, torch.as_tensor(y_np, dtype=dtype, device=device).reshape(1, 1, setup.n_det, setup.n_det),
                         setup.reference(idx)))

    configs = candidate_configs(args.grid)[: args.max_configs]
    print(f"{len(configs)} configs x {len(frames)} calibration frames; background={args.background_model}", flush=True)
    rows = []
    for i, c in enumerate(configs, start=1):
        tic = time.perf_counter()
        scores = []
        for idx, y, ref in problems:
            with torch.no_grad():
                x0 = spectral_init(y, op, cfg, c, support)
            s = register_and_score(x0[0].reshape(setup.n_obj, setup.n_obj).cpu().numpy(), ref, setup.support_score)
            s.pop("aligned")
            scores.append(s)
        row = {"config": config_name(c), **{k: c.get(k) for k in ("method", "alpha", "keep_frac", "divergence",
                                                                  "power_iters", "sigma", "refine_iters", "precond")},
               "init_psnr_db": float(np.mean([s["magnitude_psnr_db"] for s in scores])),
               "init_psnr_std": float(np.std([s["magnitude_psnr_db"] for s in scores])),
               "init_ssim": float(np.mean([s["magnitude_ssim"] for s in scores])),
               "init_nrmse": float(np.mean([s["complex_nrmse"] for s in scores])),
               "time_per_frame_s": (time.perf_counter() - tic) / len(problems)}
        rows.append(row)
        print(f"[{i:3d}/{len(configs)}] init PSNR {row['init_psnr_db']:6.2f} dB  SSIM {row['init_ssim']:.3f}  "
              f"{row['time_per_frame_s']:.1f} s/frame  {row['config']}", flush=True)

    if args.downstream_iters > 0:
        ranked = sorted(rows, key=lambda r: -r["init_psnr_db"])
        chosen = [r for r in ranked if r["method"] != "uniform"][: args.downstream_top]
        chosen += [r for r in rows if r["method"] == "uniform"]
        switcher.max_iter = args.downstream_iters
        for r in chosen:
            c = next(cc for cc in configs if config_name(cc) == r["config"])
            finals = []
            for idx, y, ref in problems:
                with torch.no_grad():
                    x0 = spectral_init(y, op, cfg, c, support)
                    x_hat, _ = switcher.forward(x0, y, op, mode="fixed", controller=controller, rollout=None,
                                                x_true=None, fixed_action=AF_ACTION, store_history=False)
                s = register_and_score(x_hat[0].reshape(setup.n_obj, setup.n_obj).cpu().numpy(), ref, setup.support_score)
                finals.append(s["magnitude_psnr_db"])
            r[f"af{args.downstream_iters}_psnr_db"] = float(np.mean(finals))
            r[f"af{args.downstream_iters}_psnr_std"] = float(np.std(finals))
            print(f"downstream AF {args.downstream_iters} it: {r[f'af{args.downstream_iters}_psnr_db']:.2f} dB "
                  f"(init {r['init_psnr_db']:.2f})  {r['config']}", flush=True)

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "config", k))
    with open(args.out_dir / "init_sweep.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    best = sorted(rows, key=lambda r: -r["init_psnr_db"])[:10]
    summary = {"frames": frames, "background_model": args.background_model, "grid": args.grid,
               "n_configs": len(rows), "top10_by_init_psnr": best}
    (args.out_dir / "init_sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nTop 5 by init PSNR:")
    for r in best[:5]:
        extra = "".join(f"  {k}={v:.2f}" for k, v in r.items() if k.startswith("af") and k.endswith("_db"))
        print(f"  {r['init_psnr_db']:6.2f} dB  {r['config']}{extra}")
    print(f"results: {args.out_dir}")


if __name__ == "__main__":
    main()
