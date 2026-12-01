"""Classical and learned PR baselines on the real CXIDB-175 frames, from a flat start.

Every method uses the same setting as the real-data APR runs: calibrated probe operator
on the coarse object grid, background kept in the amplitude fidelities (cdtools model),
the same object model (--object-model: real non-negative by default, i.e. known flat phase;
passive = |x| <= 1 with free phase, the earlier runs) with probe support, uniform
initialization on the support (the RPI default; no spectral initialization), and 600 iterations.

Projection-type methods (ER/AP, PAP, RAAR, ADMM) assume A^H A = I, which the speckled
real probe violates. Each is run twice: as implemented in the library ("plain"), and with
the back-projection replaced by D^-1 A^H, D = A^H A 1 (the usual ptychographic
normalization; "pinv").

Hyperparameters are selected on calibration frames (never the held-out test frames) by
mean magnitude PSNR (scoring v2, real_data_common.register_and_score); the selected setting is
then run on the held-out frames. Grids include lower values where the earlier selection sat at
the lower edge (TV strength, RPI step, WF step, ER and ADMM rho).

Results go to real_data/runs/real_data_baselines_realnonneg (real non-negative) or
real_data/runs/real_data_baselines_passive (passive) unless --out-dir is given; the earlier
passive run with the old scoring stays in real_data/runs/real_data_baselines.

Usage (from the repository root, torch-env):
    python real_data/code/real_data_baselines.py
    python real_data/code/real_data_baselines.py --methods af raar_pinv --tune-frames 3   # subset
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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
from real_data_common import CALIB_DIR, SCORE_KEYS, register_and_score  # noqa: E402
from real_data_operator import ProbeCDPOperator  # noqa: E402

ROOT = real_data_setup.ROOT
RUNS = ROOT / "real_data" / "runs"
SOLVERS = ["raar", "admm", "amplitude_flow", "unrolled_raf", "rpi_adam", "ap", "pap", "wirtinger_flow",
           "phasemax_convex", "on_red"]
LIKELIHOODS = ["robust", "amplitude", "gaussian", "phasemax"]
PRIORS = ["none", "drunet_legacy", "tv_legacy"]


def action(solver, likelihood="amplitude", prior="none", **kw):
    return {"solver": solver, "likelihood": likelihood, "prior": prior, **kw}


# name -> (label, base action, parameter name, grid, uses D^-1 A^H back-projection, unrolled checkpoint)
METHODS = {
    "er":          ("Error reduction (AP)", action("ap"), "rho", [0.01, 0.1, 1.0, 10.0], False, None),
    "er_pinv":     ("Error reduction (AP), D^-1 A^H", action("ap"), "rho", [0.01, 0.1, 1.0, 10.0], True, None),
    "pap":         ("PAP", action("pap"), None, [None], False, None),
    "pap_pinv":    ("PAP, D^-1 A^H", action("pap"), None, [None], True, None),
    "raar":        ("RAAR", action("raar", rho=1.0), "raar_beta", [0.5, 0.75, 0.9], False, None),
    "raar_pinv":   ("RAAR, D^-1 A^H", action("raar", rho=1.0), "raar_beta", [0.5, 0.75, 0.9], True, None),
    "admm":        ("Robust ADMM", action("admm", "robust"), "rho", [0.01, 0.1, 1.0, 3.5], False, None),
    "admm_pinv":   ("Robust ADMM, D^-1 A^H", action("admm", "robust"), "rho", [0.01, 0.1, 1.0, 3.5], True, None),
    "wf":          ("(Truncated) Wirtinger flow", action("wirtinger_flow", "gaussian"), "step_size", [0.0001, 0.001, 0.01, 0.1], False, None),
    "af":          ("Amplitude flow (RAF-type)", action("amplitude_flow"), "step_size", [0.3, 1.0, 3.0], False, None),
    "phasemax":    ("PhaseMax", action("phasemax_convex", "phasemax"), "step_size", [0.01, 0.1, 1.0], False, None),
    "rpi_adam":    ("RPI iteration (Adam)", action("rpi_adam"), "step_size", [0.01, 0.03, 0.11, 0.3], False, None),
    "af_tv":       ("Amplitude flow + TV", action("amplitude_flow", prior="tv_legacy", step_size=1.0), "prior_strength", [0.0005, 0.001, 0.002, 0.005, 0.02], False, None),
    "af_drunet":   ("Amplitude flow + DRUNet", action("amplitude_flow", prior="drunet_legacy", step_size=1.0), "prior_strength", [0.005, 0.02], False, None),
    "online_red":  ("Online RED + DRUNet", action("on_red", prior="drunet_legacy", raar_beta=0.55), "grid", [
        {"step_size": 0.5, "prior_strength": 0.01}, {"step_size": 0.5, "prior_strength": 0.02},
        {"step_size": 1.0, "prior_strength": 0.01}, {"step_size": 1.0, "prior_strength": 0.02}], False, None),
    "unrolled_raf":          ("Unrolled RAF (this machine's B8A)", action("unrolled_raf"), None, [None], False,
                              "real_data/checkpoints/B8A_unrolled_raf.pt"),
    "unrolled_raf_rebuttal": ("Unrolled RAF (rebuttal B8A)", action("unrolled_raf"), None, [None], False,
                              "real_data/checkpoints/B8A_unrolled_raf_rebuttal.pt"),
}


class PinvProbeOperator(ProbeCDPOperator):
    """Same forward model; back-projection D^-1 A^H with D = A^H A 1 (for projection-type methods only)."""

    def set_diag(self, d: torch.Tensor) -> None:
        self._d_inv = (1.0 / d).to(self.cdtype)

    def field_adjoint(self, field: torch.Tensor) -> torch.Tensor:
        return super().field_adjoint(field) * self._d_inv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calib-dir", type=Path, default=CALIB_DIR)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Default: real_data/runs/real_data_baselines_<object model>.")
    parser.add_argument("--unrolled-background", default="ignore", choices=["ignore", "aware"],
                        help="ignore (default): Unrolled RAF keeps the data term it was trained with "
                             "(subtract and clip); aware: background-aware data term. Selected on the baseline "
                             "tuning frames (calibration split): aware is 0.2 dB worse for both checkpoints.")
    parser.add_argument("--object-model", default="real_nonneg", choices=list(real_data_object_model.CONSTRAINTS),
                        help="real_nonneg (default): known flat phase; passive: |x| <= 1, phase free.")
    parser.add_argument("--methods", nargs="*", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--tune-frames", type=int, default=5, help="Calibration frames for hyperparameter selection.")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def settings(name: str) -> list[dict]:
    _, base, param, grid, _, _ = METHODS[name]
    out = []
    for value in grid:
        a = dict(base)
        if param == "grid":
            a.update(value)
        elif param is not None:
            a[param] = value
        out.append(a)
    return out


def main() -> None:
    args = parse_args()
    if args.out_dir is None:
        args.out_dir = RUNS / ("real_data_baselines_realnonneg" if args.object_model == "real_nonneg"
                               else "real_data_baselines_passive")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    setup = real_data_setup.prepare(args.calib_dir, device=args.device, background_model="additive")
    tune_frames = sorted(rng.choice(setup.split["train"], size=args.tune_frames, replace=False).tolist())
    test_frames = setup.split["heldout"]
    assert not set(tune_frames) & set(test_frames)

    def build(checkpoint: str | None):
        extra = ["--likelihood-portfolio", *LIKELIHOODS, "--prior-portfolio", *PRIORS]
        if checkpoint:
            extra += ["--learned-action-checkpoint", checkpoint]
        _, sw, cfg, _, _, dev, dt, cdt = real_data_setup.build_agent(
            setup.n_obj, args.iterations, 0, args.device, real_data_setup.CHECKPOINT, args.out_dir,
            extra_args=extra, solver_names=SOLVERS, load=False)
        real_data_background_fidelity.install(sw)
        real_data_background_fidelity.install_unrolled(aware=args.unrolled_background == "aware")
        return sw, cfg, dev, dt, cdt

    switchers = {}
    real_data_object_model.install(torch.as_tensor(setup.support_proj), a_max=1.0, constraint=args.object_model)
    sw0, cfg0, device, dtype, cdtype = build(None)
    switchers[None] = sw0
    op = setup.operator(dtype, cdtype, device, g2=1.0, with_background=True)
    op_pinv = PinvProbeOperator(setup.tight_probe, setup.n_obj, dtype, cdtype, device)
    op_pinv.background = op.background
    ones = torch.as_tensor(setup.support_proj.reshape(1, -1), dtype=cdtype, device=device)
    d = op.field_adjoint(op.field(ones)).real
    op_pinv.set_diag(d.clamp_min(0.05 * float(d[ones.real > 0].mean())))
    x0 = real_data_setup.uniform_init(setup, 1, 1.0, cdtype, device)

    data = {}
    for idx in tune_frames + test_frames:
        y_np, _ = setup.normalize(setup.measured(idx), "glass")
        data[idx] = (torch.as_tensor(y_np, dtype=dtype, device=device).reshape(1, 1, setup.n_det, setup.n_det),
                     setup.reference(idx))

    def run(name: str, act: dict, idx: int):
        checkpoint = METHODS[name][5]
        if checkpoint not in switchers:
            switchers[checkpoint] = build(checkpoint)[0]
        sw = switchers[checkpoint]
        y, ref = data[idx]
        operator = op_pinv if METHODS[name][4] else op
        torch.manual_seed(0)
        tic = time.perf_counter()
        with torch.no_grad():
            x_hat, _ = sw.forward(x0.clone(), y, operator, mode="fixed", controller=sw.controller, rollout=None,
                                  x_true=None, fixed_action=act, store_history=False)
        elapsed = time.perf_counter() - tic
        est = x_hat[0].reshape(setup.n_obj, setup.n_obj).cpu().numpy()
        if not np.isfinite(est).all():
            return None, est, elapsed
        s = register_and_score(est, ref, setup.support_score)
        return s, s.pop("aligned"), elapsed

    table = []
    for name in args.methods:
        label = METHODS[name][0]
        mdir = args.out_dir / name
        if args.skip_existing and (mdir / "summary.json").exists():
            print(f"skip {name}", flush=True)
            table.append(json.loads((mdir / "summary.json").read_text(encoding="utf-8")))
            continue
        mdir.mkdir(parents=True, exist_ok=True)
        tuning = []
        for act in settings(name):
            psnrs = []
            for idx in tune_frames:
                s, _, _ = run(name, act, idx)
                psnrs.append(s["magnitude_psnr_db"] if s else float("nan"))
            tuning.append({"action": act, "tune_psnr_db": float(np.nanmean(psnrs)) if np.isfinite(psnrs).any() else float("nan")})
            print(f"[tune] {name:<22} {json.dumps({k: v for k, v in act.items() if k not in ('solver', 'likelihood', 'prior')})}"
                  f" -> {tuning[-1]['tune_psnr_db']:.2f} dB", flush=True)
        valid = [t for t in tuning if np.isfinite(t["tune_psnr_db"])]
        best = max(valid, key=lambda t: t["tune_psnr_db"])["action"] if valid else tuning[0]["action"]
        rows = []
        for idx in test_frames:
            s, aligned, elapsed = run(name, best, idx)
            row = {"frame": int(idx), "time_s": elapsed}
            if s is None:
                row.update({"diverged": True, **{k: float("nan") for k in SCORE_KEYS}})
            else:
                row.update(s)
                np.savez_compressed(mdir / f"frame_{idx:03d}.npz", estimate=aligned, reference=data[idx][1],
                                    support=setup.support_score)
            rows.append(row)
        metrics = (*SCORE_KEYS, "time_s")
        summary = {"method": name, "label": label, "selected_action": best, "tuning": tuning,
                   "tune_frames": tune_frames, "iterations": args.iterations, "init": "uniform",
                   "background_model": "additive", "object_model": args.object_model, "scoring": "v2",
                   "unrolled_background": args.unrolled_background,
                   "frames": rows,
                   "mean": {m: float(np.nanmean([r[m] for r in rows])) for m in metrics},
                   "std": {m: float(np.nanstd([r[m] for r in rows])) for m in metrics},
                   "n_diverged": int(sum(r.get("diverged", False) for r in rows))}
        (mdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        table.append(summary)
        m = summary["mean"]
        print(f"[test] {name:<22} magnitude PSNR {m['magnitude_psnr_db']:.2f} dB  SSIM {m['magnitude_ssim']:.3f}  "
              f"phase {m['phase_rms_glass_rad']:.3f} rad  NRMSE {m['complex_nrmse']:.3f}  "
              f"({summary['n_diverged']} diverged)", flush=True)

    lines = [f"Object model: {args.object_model}; scoring v2 (magnitude and phase separately, aligned).", "",
             "| Method | Selected setting | Magnitude PSNR (dB) | Magnitude SSIM | Phase RMS on glass (rad) | "
             "Chrome/glass | Complex NRMSE | Time (s) |",
             "|---|---|---|---|---|---|---|---|"]
    for s in sorted(table, key=lambda s: -np.nan_to_num(s["mean"].get("magnitude_psnr_db", np.nan), nan=-1e9)):
        if "magnitude_psnr_db" not in s["mean"]:
            continue  # summary from the old scoring (skipped with --skip-existing)
        act = {k: v for k, v in s["selected_action"].items() if k not in ("solver", "likelihood", "prior")}
        m, sd = s["mean"], s["std"]
        lines.append(f"| {s['label']} | {json.dumps(act) if act else '-'} | "
                     f"{m['magnitude_psnr_db']:.2f} ± {sd['magnitude_psnr_db']:.2f} | "
                     f"{m['magnitude_ssim']:.3f} ± {sd['magnitude_ssim']:.3f} | "
                     f"{m['phase_rms_glass_rad']:.3f} ± {sd['phase_rms_glass_rad']:.3f} | "
                     f"{m['chrome_glass_ratio']:.3f} | {m['complex_nrmse']:.3f} ± {sd['complex_nrmse']:.3f} | "
                     f"{m['time_s']:.1f} |")
    (args.out_dir / "baselines_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
