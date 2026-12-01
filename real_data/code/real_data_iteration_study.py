"""Performance vs number of iterations on the 10 held-out CXIDB-175 frames (real non-negative model).

* Baselines (fixed actions with their settings selected on calibration frames): one long run per
  frame; every 10th iterate is scored, so one run gives the result for every budget K.
* Agents (retrained APR and random switching): their state contains the fraction of the budget used
  (iteration / K), so an agent run with budget K is not a prefix of a longer run. Each budget K is
  therefore a separate run, scored on its final iterate. The longest run is also scored every 10th
  iterate, to show the trajectory within a run.

Scores are the scoring-v2 magnitude PSNR / SSIM and phase error on glass; each run's alignment
shift is estimated once from its final iterate and reused for its intermediate iterates.

Usage (from the repository root):
    python real_data/code/real_data_iteration_study.py            # up to 600 iterations, ~1 h on an RTX 3090
    python real_data/code/real_data_iteration_study.py --plot-only
Writes real_data/runs/real_data_iteration_study/results.json and runs/figures/iterations.png.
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
from real_data_common import best_shift, register_and_score  # noqa: E402

RUNS = real_data_setup.ROOT / "real_data" / "runs"
OUT = RUNS / "real_data_iteration_study"
BASELINES = [  # (summary folder in real_data_baselines_realnonneg, label)
    ("af_tv", "AF + TV"),
    ("af_drunet", "AF + DRUNet"),
    ("af", "AF"),
    ("rpi_adam", "RPI Adam"),
    ("unrolled_raf_rebuttal", "Unrolled RAF"),
]
AGENTS = [
    ("real_data_train_v2/controller_best.pt", "APR (retrained)"),
    ("real_data_train_v2_epoch0/controller_best.pt", "Random switching"),
]
BUDGETS = [50, 100, 200, 300, 400, 600]
STRIDE = 10


def score_run(history: list, final: np.ndarray, ref: np.ndarray, sup: np.ndarray, n: int, n_iter: int) -> dict:
    shift = best_shift(final, ref, sup)
    images = [(j * STRIDE + 1, x[0].reshape(n, n).cpu().numpy()) for j, x in enumerate(history)]
    if not images or images[-1][0] != n_iter:
        images.append((n_iter, final))  # the final iterate, when the stride does not land on it
    curve = []
    for it, img in images:
        s = register_and_score(img, ref, sup, shift=shift)
        curve.append({"iteration": it, "psnr": s["magnitude_psnr_db"], "ssim": s["magnitude_ssim"],
                      "phase": s["phase_rms_glass_rad"]})
    return {"curve": curve}


def final_scores(final: np.ndarray, ref: np.ndarray, sup: np.ndarray) -> dict:
    s = register_and_score(final, ref, sup)
    return {"psnr": s["magnitude_psnr_db"], "ssim": s["magnitude_ssim"], "phase": s["phase_rms_glass_rad"]}


def run(args) -> dict:
    setup = real_data_setup.prepare(device=args.device, background_model="additive")
    meta = torch.load(RUNS / AGENTS[0][0], map_location="cpu", weights_only=False)["metadata"]
    extra = ["--likelihood-portfolio", *meta["likelihood_portfolio"], "--prior-portfolio", *meta["prior_portfolio"],
             "--learned-action-checkpoint", meta["learned_action_checkpoint"]]
    controllers = {}
    switcher = cfg = dev = dt = cdt = None
    for ckpt, label in AGENTS:
        controller, switcher_i, cfg_i, _, _, dev, dt, cdt = real_data_setup.build_agent(
            setup.n_obj, max(args.budgets), 0, args.device, RUNS / ckpt, args.out, extra_args=extra,
            solver_names=meta["solver_portfolio"], load=True)
        controller.eval()
        controllers[label] = controller
        if switcher is None:
            switcher, cfg = switcher_i, cfg_i
    real_data_background_fidelity.install(switcher)
    real_data_background_fidelity.install_unrolled(aware=meta.get("unrolled_background", "ignore") == "aware")
    real_data_object_model.install(torch.as_tensor(setup.support_proj), a_max=1.0, constraint="real_nonneg")
    op = setup.operator(dt, cdt, dev, with_background=True)
    n = setup.n_obj
    sup = setup.support_score
    actions = {name: json.loads((RUNS / "real_data_baselines_realnonneg" / name / "summary.json")
                                .read_text(encoding="utf-8"))["selected_action"] for name, _ in BASELINES}

    budgets = sorted(args.budgets)
    frames = args.frames or setup.split["heldout"]
    results = {"budgets": budgets, "stride": STRIDE, "frames": frames, "baselines": {}, "agents": {}}
    for idx in frames:
        ref = setup.reference(idx)
        y_np, _ = setup.normalize(setup.measured(idx), "glass")
        y = torch.as_tensor(y_np, dtype=dt, device=dev).reshape(1, 1, setup.n_det, setup.n_det)
        x0 = real_data_setup.uniform_init(setup, 1, 1.0, cdt, dev)
        switcher.max_iter = max(budgets)
        real_data_rpi_template.set_step_scale(1.0)  # baselines tune the RPI learning rate directly
        for name, label in BASELINES:
            torch.manual_seed(0)
            with torch.no_grad():
                x_hat, hist = switcher.forward(x0.clone(), y, op, mode="fixed", controller=controllers[AGENTS[0][1]],
                                               rollout=None, x_true=None, fixed_action=actions[name],
                                               store_history=True, history_stride=STRIDE, store_on_cpu=True)
            final = x_hat[0].reshape(n, n).cpu().numpy()
            results["baselines"].setdefault(label, {})[str(idx)] = score_run(hist, final, ref, sup, n, max(budgets))
            print(f"frame {idx} {label}: final {results['baselines'][label][str(idx)]['curve'][-1]['psnr']:.2f} dB",
                  flush=True)
        real_data_rpi_template.set_step_scale(float(meta.get("rpi_step_scale", 1.0)))
        for label, controller in controllers.items():
            per_budget = {}
            for k in budgets:
                switcher.max_iter = k
                torch.manual_seed(1000 + idx)
                with torch.no_grad():
                    x_hat, hist = switcher.forward(x0.clone(), y, op, mode="rl", controller=controller, rollout=None,
                                                   x_true=None, deterministic=False, store_history=k == max(budgets),
                                                   history_stride=STRIDE, store_on_cpu=True)
                final = x_hat[0].reshape(n, n).cpu().numpy()
                per_budget[str(k)] = final_scores(final, ref, sup)
                if k == max(budgets):
                    per_budget["trajectory"] = score_run(hist, final, ref, sup, n, k)["curve"]
            results["agents"].setdefault(label, {})[str(idx)] = per_budget
            print(f"frame {idx} {label}: " + ", ".join(f"K={k}: {per_budget[str(k)]['psnr']:.2f}" for k in budgets),
                  flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "results.json").write_text(json.dumps(results), encoding="utf-8")
    return results


def plot(results: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Categorical slots in fixed order (reference palette, validated for adjacent pairs).
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    ink, ink2, grid = "#0b0b0b", "#52514e", "#e4e3df"
    labels = [lab for _, lab in AGENTS] + [lab for _, lab in BASELINES]
    color = {lab: colors[i] for i, lab in enumerate(labels)}
    budgets = results["budgets"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), facecolor="white")
    for ax, key, ylabel in ((axes[0], "psnr", "magnitude PSNR (dB)"), (axes[1], "ssim", "magnitude SSIM")):
        ends = []
        for label, frames in results["baselines"].items():
            curves = np.array([[c[key] for c in f["curve"]] for f in frames.values()])
            its = [c["iteration"] for c in next(iter(frames.values()))["curve"]]
            mean = curves.mean(axis=0)
            ax.plot(its, mean, color=color[label], linewidth=1.8, label=label)
            ends.append((mean[-1], label))
        for label, frames in results["agents"].items():
            mean_k = [np.mean([f[str(k)][key] for f in frames.values()]) for k in budgets]
            ax.plot(budgets, mean_k, color=color[label], linewidth=2.2, marker="o", markersize=6, label=f"{label} (budget K)")
            traj = np.array([[c[key] for c in f["trajectory"]] for f in frames.values()]).mean(axis=0)
            its = [c["iteration"] for c in next(iter(frames.values()))["trajectory"]]
            ax.plot(its, traj, color=color[label], linewidth=1.0, linestyle=":", alpha=0.9)
            ends.append((mean_k[-1], label))
        if max(budgets) > 600:
            ax.axvline(600, color=ink2, linewidth=0.8, linestyle="--")
            ax.text(600, ax.get_ylim()[0], " 600 (paper)", color=ink2, fontsize=8, va="bottom")
        ax.set_xscale("log")
        ax.set_xlabel("iterations (log scale)", fontsize=9, color=ink2)
        ax.set_ylabel(ylabel, fontsize=9, color=ink2)
        ax.grid(True, color=grid, linewidth=0.8)
        ax.tick_params(labelsize=8, colors=ink2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
    axes[0].set_title("Magnitude PSNR, mean over the 10 test frames", fontsize=10, color=ink)
    axes[1].set_title("Magnitude SSIM, mean over the 10 test frames", fontsize=10, color=ink)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Performance vs iterations (real non-negative object model). Agents: final result of a run with "
                 "budget K (markers); dotted: trajectory within the longest run.", fontsize=10, color=ink)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frames", type=int, nargs="*", default=None, help="Default: the 10 held-out frames.")
    parser.add_argument("--budgets", type=int, nargs="*", default=BUDGETS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    results = (json.loads((args.out / "results.json").read_text(encoding="utf-8")) if args.plot_only else run(args))
    figure = RUNS / "figures" / "iterations.png" if args.out == OUT else args.out / "iterations.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    plot(results, figure)
    print("saved", figure)
    for label, frames in results["agents"].items():
        print(label, {k: round(float(np.mean([f[str(k)]["psnr"] for f in frames.values()])), 2) for k in results["budgets"]})
    for label, frames in results["baselines"].items():
        curves = np.array([[c["psnr"] for c in f["curve"]] for f in frames.values()]).mean(axis=0)
        its = [c["iteration"] for c in next(iter(frames.values()))["curve"]]
        pick = {k: round(float(curves[min(range(len(its)), key=lambda i: abs(its[i] - k))]), 2) for k in results["budgets"]}
        print(label, pick, "| best", round(float(curves.max()), 2), "at", its[int(curves.argmax())])


if __name__ == "__main__":
    main()
