"""Reconstructions and agent actions at a fixed iteration budget (default 300) on the CXIDB-175 test frames.

Runs, on the 10 held-out frames and with the real non-negative object model:
* the retrained agent and random switching (untrained controller), budget K (the agents' state
  contains iteration / K, so these are genuine K-iteration runs; seeds as in
  real_data_iteration_study.py, so the agent's numbers match its K-budget point there);
* the baselines with their selected settings, K iterations.

Writes, under real_data/runs/real_data_budget<K>/: per method frame_XXX.npz (aligned estimate,
reference, support), the agents' per-iteration actions (frame_XXX_actions.json), scores.json with
mean scores, and three figures in real_data/runs/figures/:
* magnitude_<K>.png       -- reconstructions (reference, agent, baselines) for a few frames + zoom;
* actions_frame<F>_<K>.png -- for one frame: magnitude PSNR vs iteration of every method, and the
  agent's choices per iteration (update template, prior, step-size control, prior strength);
* actions_all_<K>.png     -- share of the 10 test frames in which the agent picks each template /
  prior at each iteration (moving average over 15 iterations).

Usage (from the repository root):
    python real_data/code/real_data_budget_figures.py                 # K = 300, ~12 min
    python real_data/code/real_data_budget_figures.py --plot-only
    python real_data/code/real_data_budget_figures.py --iterations 300 --trace-all --trace-ssim \
        --agent-checkpoint real_data_train_v4_scaled/controller_best.pt --agent-label "Second agent v4" --tag v4
    (add --save-best to also keep every method's best iterate, used by real_data_final_figures.py)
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
from real_data_common import SCORE_KEYS, best_shift, register_and_score, support_ssim  # noqa: E402

RUNS = real_data_setup.ROOT / "real_data" / "runs"
AGENT_LABEL = "APR (retrained)"  # --agent-label
AGENTS = [("apr", "real_data_train_v2/controller_best.pt", AGENT_LABEL),
          ("random", "real_data_train_v2_epoch0/controller_best.pt", "Random switching")]
BASELINES = [("af_tv", "AF + TV"), ("unrolled_raf_rebuttal", "Unrolled RAF"), ("af", "AF"), ("rpi_adam", "RPI Adam"),
             ("af_drunet", "AF + DRUNet")]
TRACE_STRIDE = 2  # scoring stride of the traced frame for K <= 300; longer budgets: about 150 points
# Colors: each template / prior wears the color of the baseline built on it (validated sets).
TEMPLATE_COLORS = {"amplitude_flow": "#e87ba4", "rpi_adam": "#008300", "unrolled_raf": "#6250d6"}
TEMPLATE_LABELS = {"amplitude_flow": "Amplitude flow", "rpi_adam": "RPI (Adam)", "unrolled_raf": "Unrolled RAF"}
PRIOR_COLORS = {"none": "#d8d6cf", "tv_legacy": "#1baf7a", "drunet_legacy": "#eda100"}
PRIOR_LABELS = {"none": "none", "tv_legacy": "TV", "drunet_legacy": "DRUNet"}
METHOD_COLORS = {AGENT_LABEL: "#2a78d6", "Random switching": "#eb6834", "AF + TV": "#1baf7a",
                 "AF + DRUNet": "#eda100", "AF": "#e87ba4", "RPI Adam": "#008300", "Unrolled RAF": "#6250d6"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DISPLAY_NAMES: dict = {}  # stored label -> label shown in test_figure (paper names, real_data_final_figures.py)


def run(args, out: Path) -> None:
    setup = real_data_setup.prepare(device=args.device, background_model="additive")
    meta = torch.load(RUNS / AGENTS[0][1], map_location="cpu", weights_only=False).get("metadata", {})
    extra = []  # as real_data_eval_agent.py: the first agent (B12) has no library metadata (scratch defaults)
    for key, flag in (("likelihood_portfolio", "--likelihood-portfolio"), ("prior_portfolio", "--prior-portfolio")):
        if meta.get(key):
            extra += [flag, *meta[key]]
    if meta.get("learned_action_checkpoint"):
        extra += ["--learned-action-checkpoint", meta["learned_action_checkpoint"]]
    solvers = meta.get("solver_portfolio") or ["raar", "admm", "amplitude_flow", "unrolled_raf"]
    agents = AGENTS[:1] if args.reuse_from else AGENTS
    baselines = [] if args.reuse_from else BASELINES
    controllers, switcher = {}, None
    for key, ckpt, _ in agents:
        controller, sw, _, _, _, dev, dt, cdt = real_data_setup.build_agent(
            setup.n_obj, args.iterations, 0, args.device, RUNS / ckpt, out, extra_args=extra,
            solver_names=solvers, load=True)
        controller.eval()
        controllers[key] = controller
        switcher = switcher or sw
    if args.allowed_solvers:
        real_data_setup.mask_solver_head(controllers["apr"], args.allowed_solvers)
    real_data_background_fidelity.install(switcher)
    real_data_background_fidelity.install_unrolled(aware=meta.get("unrolled_background", "ignore") == "aware")
    real_data_object_model.install(torch.as_tensor(setup.support_proj), a_max=1.0, constraint="real_nonneg")
    switcher.max_iter = args.iterations
    op = setup.operator(dt, cdt, dev, with_background=True)
    n, sup = setup.n_obj, setup.support_score
    actions = {k: json.loads((RUNS / "real_data_baselines_realnonneg" / k / "summary.json").read_text(encoding="utf-8"))
               ["selected_action"] for k, _ in baselines}
    scores = {label: [] for _, _, label in agents} | {label: [] for _, label in baselines}
    traces, traces_all, traces_ssim, best_iterates = {}, {}, {}, {}
    stride = max(TRACE_STRIDE, args.iterations // 150)
    for idx in setup.split["heldout"]:
        ref = setup.reference(idx)
        y_np, _ = setup.normalize(setup.measured(idx), "glass")
        y = torch.as_tensor(y_np, dtype=dt, device=dev).reshape(1, 1, setup.n_det, setup.n_det)
        x0 = real_data_setup.uniform_init(setup, 1, 1.0, cdt, dev)
        keep = args.trace_all or idx == args.trace_frame
        runs = []
        real_data_rpi_template.set_step_scale(float(meta.get("rpi_step_scale") or 1.0))
        for key, _, label in agents:
            torch.manual_seed(1000 + idx)
            with torch.no_grad():
                x_hat, hist, acts = switcher.forward(x0.clone(), y, op, mode="rl", controller=controllers[key],
                                                     rollout=None, x_true=None, deterministic=False,
                                                     store_history=keep, history_stride=stride,
                                                     store_on_cpu=True, return_actions=True)
            runs.append((key, label, x_hat, hist, acts))
        real_data_rpi_template.set_step_scale(1.0)  # baselines tune the RPI learning rate directly
        for key, label in baselines:
            torch.manual_seed(0)
            with torch.no_grad():
                x_hat, hist = switcher.forward(x0.clone(), y, op, mode="fixed", controller=controllers["apr"],
                                               rollout=None, x_true=None, fixed_action=actions[key],
                                               store_history=keep, history_stride=stride, store_on_cpu=True)
            runs.append((key, label, x_hat, hist, None))
        for key, label, x_hat, hist, acts in runs:
            est = x_hat[0].reshape(n, n).cpu().numpy()
            s = register_and_score(est, ref, sup)
            aligned = s.pop("aligned")
            scores[label].append({"frame": int(idx), **s})
            folder = out / key
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / f"frame_{idx:03d}.npz", estimate=aligned, reference=ref, support=sup)
            if acts is not None:
                (folder / f"frame_{idx:03d}_actions.json").write_text(json.dumps(acts), encoding="utf-8")
            if keep:
                shift = best_shift(est, ref, sup)
                curve = [(j * stride + 1, magnitude_psnr(x[0].reshape(n, n).cpu().numpy(), ref, sup, shift))
                         for j, x in enumerate(hist)]
                curve.append((args.iterations, s["magnitude_psnr_db"]))
                traces_all.setdefault(label, {})[str(idx)] = curve
                if args.trace_ssim:
                    curve_ssim = [(j * stride + 1, magnitude_ssim(x[0].reshape(n, n).cpu().numpy(), ref, sup, shift))
                                  for j, x in enumerate(hist)]
                    curve_ssim.append((args.iterations, s["magnitude_ssim"]))
                    traces_ssim.setdefault(label, {})[str(idx)] = curve_ssim
                if idx == args.trace_frame:
                    traces[label] = curve
                if args.save_best:  # best iterate on the trace grid (chosen with the reference: oracle stopping)
                    j = int(np.argmax([v for _, v in curve]))
                    x_best = x_hat[0] if j == len(hist) else hist[j][0]
                    sb = register_and_score(x_best.reshape(n, n).cpu().numpy(), ref, sup)
                    (out / f"{key}_best").mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(out / f"{key}_best" / f"frame_{idx:03d}.npz", estimate=sb.pop("aligned"),
                                        reference=ref, support=sup, iteration=curve[j][0])
                    best_iterates.setdefault(label, []).append({"frame": int(idx), "iteration": curve[j][0], **sb})
        print(f"frame {idx}: " + ", ".join(f"{label} {scores[label][-1]['magnitude_psnr_db']:.2f}"
                                           for label in scores), flush=True)
    summary = {"iterations": args.iterations, "trace_frame": args.trace_frame, "traces": traces,
               "traces_all": traces_all, "traces_all_ssim": traces_ssim,
               "mean": {label: {k: float(np.mean([r[k] for r in rows])) for k in SCORE_KEYS}
                        for label, rows in scores.items()},
               "frames": scores, "best_iterate": best_iterates}
    if args.reuse_from:  # random switching and baselines: same seeds and budget, so taken from that run
        source = json.loads((RUNS / args.reuse_from / "scores.json").read_text(encoding="utf-8"))
        assert source["iterations"] == args.iterations, "--reuse-from run has another budget"
        reused = {AGENTS[1][2], *(label for _, label in BASELINES)}
        for field in ("traces", "traces_all", "traces_all_ssim", "mean", "frames"):
            summary[field] |= {k: v for k, v in source.get(field, {}).items() if k in reused}
        summary["reused_from"] = args.reuse_from
    (out / "scores.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def magnitude_psnr(est: np.ndarray, ref: np.ndarray, sup: np.ndarray, shift) -> float:
    """Magnitude PSNR of scoring v2 with a given alignment shift (no SSIM; fast, for trajectories)."""
    from scipy.ndimage import fourier_shift

    e = np.abs(np.fft.ifft2(fourier_shift(np.fft.fft2(est), shift))[sup])
    r = np.abs(ref[sup])
    scale = e @ r / max(e @ e, 1e-12)
    return float(10 * np.log10(r.max() ** 2 / np.mean((scale * e - r) ** 2)))


def magnitude_ssim(est: np.ndarray, ref: np.ndarray, sup: np.ndarray, shift) -> float:
    """Magnitude SSIM of scoring v2 with a given alignment shift (for trajectories)."""
    from scipy.ndimage import fourier_shift

    reg = np.abs(np.fft.ifft2(fourier_shift(np.fft.fft2(est), shift)))
    r = np.abs(ref)
    scale = reg[sup] @ r[sup] / max(reg[sup] @ reg[sup], 1e-12)
    return support_ssim(scale * reg, r, sup, float(r[sup].max()))


def strip(ax, values, colors, labels, title):
    for i, v in enumerate(values):
        ax.axvspan(i + 0.5, i + 1.5, color=colors[v], linewidth=0)
    ax.set_xlim(0.5, len(values) + 0.5)
    ax.set_yticks([])
    ax.set_ylabel(title, fontsize=8.5, color=INK, rotation=0, ha="right", va="center")
    share = {k: 100 * values.count(k) / len(values) for k in colors}
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in colors]
    ax.legend(handles, [f"{labels[k]} ({share[k]:.0f}%)" for k in colors], loc="upper left",
              bbox_to_anchor=(1.005, 1.15), frameon=False, fontsize=8)


def end_labels(ax, ends, x_end, gap_fraction=0.05):
    """Right-hand line labels: spread apart vertically, each with a short swatch in the series color
    and a faint leader from the line end that stops before the swatch (text stays in ink)."""
    lo, hi = ax.get_ylim()
    gap = gap_fraction * (hi - lo)
    rows = sorted([value, value, text, color] for value, text, color in ends)
    for i in range(1, len(rows)):
        rows[i][1] = max(rows[i][1], rows[i - 1][1] + gap)
    if rows and rows[-1][1] > hi:  # shift down if the stack runs past the top
        shift = rows[-1][1] - hi
        for row in rows:
            row[1] -= shift
    x0, x1, x2 = x_end * 1.015, x_end * 1.045, x_end * 1.055
    for value, y, text, color in rows:
        ax.plot([x_end, x0], [value, y], color=GRID, linewidth=0.8, clip_on=False)
        ax.plot([x0, x1], [y, y], color=color, linewidth=2.2, clip_on=False, solid_capstyle="round")
        ax.text(x2, y, text, fontsize=8, color=INK, va="center")


def axis_style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(labelsize=8, colors=INK2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def trace_figure(out: Path, fig_path: Path) -> None:
    summary = json.loads((out / "scores.json").read_text(encoding="utf-8"))
    k, frame = summary["iterations"], summary["trace_frame"]
    acts = json.loads((out / "apr" / f"frame_{frame:03d}_actions.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(14, 6.2), facecolor="white")
    gs = fig.add_gridspec(4, 2, width_ratios=[1.05, 1.0], height_ratios=[0.5, 0.5, 1, 1], hspace=0.55, wspace=0.42)
    ax = fig.add_subplot(gs[:, 0])
    ends = []
    for label, curve in summary["traces"].items():
        its, psnr = zip(*curve)
        lw = 2.4 if label == AGENT_LABEL else 1.5
        ax.plot(its, psnr, color=METHOD_COLORS[label], linewidth=lw)
        ends.append((psnr[-1], f"{label} {psnr[-1]:.2f}", METHOD_COLORS[label]))
    end_labels(ax, ends, k)
    ax.set_xlim(0, k * 1.4)
    ax.set_xlabel("iteration", fontsize=9, color=INK2)
    ax.set_ylabel("magnitude PSNR (dB)", fontsize=9, color=INK2)
    ax.set_title(f"Frame {frame}: magnitude PSNR vs iteration (budget {k})", fontsize=10, color=INK)
    axis_style(ax)
    strip(fig.add_subplot(gs[0, 1]), [a["solver"] for a in acts], TEMPLATE_COLORS, TEMPLATE_LABELS, "template")
    strip(fig.add_subplot(gs[1, 1]), [a["prior"] for a in acts], PRIOR_COLORS, PRIOR_LABELS, "prior")
    its = np.arange(1, len(acts) + 1)
    ax = fig.add_subplot(gs[2, 1])
    for t, c in TEMPLATE_COLORS.items():
        sel = [i for i, a in enumerate(acts) if a["solver"] == t]
        ax.scatter(its[sel], [acts[i]["step_size"] for i in sel], s=7, color=c, label=TEMPLATE_LABELS[t])
    ax.set_yscale("log")
    ax.set_xlim(0.5, len(acts) + 0.5)
    ax.set_ylabel("step control", fontsize=8.5, color=INK2)
    ax.set_title("Step-size control per iteration, colored by template (RPI: learning rate = 0.03 x control)",
                 fontsize=8.5, color=INK)
    axis_style(ax)
    ax = fig.add_subplot(gs[3, 1])
    for p in ("tv_legacy", "drunet_legacy"):
        sel = [i for i, a in enumerate(acts) if a["prior"] == p]
        ax.scatter(its[sel], [acts[i]["prior_strength"] for i in sel], s=7, color=PRIOR_COLORS[p], label=PRIOR_LABELS[p])
    ax.set_xlim(0.5, len(acts) + 0.5)
    ax.set_ylabel("prior strength", fontsize=8.5, color=INK2)
    ax.set_xlabel("iteration", fontsize=9, color=INK2)
    ax.set_title("Prior strength when a prior is applied (TV / DRUNet)", fontsize=8.5, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.005, 1.0))
    axis_style(ax)
    fig.suptitle(f"{AGENT_LABEL} on held-out frame {frame}, {k} iterations: reconstruction progress and the "
                 "actions it chooses (stochastic policy)", fontsize=10.5, color=INK)
    fig.savefig(fig_path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def usage_figure(out: Path, fig_path: Path) -> None:
    summary = json.loads((out / "scores.json").read_text(encoding="utf-8"))
    k = summary["iterations"]
    files = sorted((out / "apr").glob("frame_*_actions.json"))
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    window = 15
    kernel = np.ones(window) / window
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), facecolor="white")
    for ax, field, colors, labels, title in (
            (axes[0], "solver", TEMPLATE_COLORS, TEMPLATE_LABELS, "Update template"),
            (axes[1], "prior", {**PRIOR_COLORS, "none": "#8a8880"}, PRIOR_LABELS, "Prior")):
        ax.set_ylim(0, 100)
        ends = []
        for name, c in colors.items():
            frac = np.mean([[a[field] == name for a in r] for r in runs], axis=0)
            smooth = np.convolve(np.pad(frac, (window // 2, window // 2), mode="edge"), kernel, mode="valid")
            its = np.arange(1, len(smooth) + 1)
            ax.plot(its, 100 * smooth, color=c, linewidth=2)
            ends.append((100 * smooth[-1], labels[name], c))
        end_labels(ax, ends, k)
        ax.set_xlim(1, k * 1.25)
        ax.set_xlabel("iteration", fontsize=9, color=INK2)
        ax.set_ylabel("share of the 10 test frames (%)", fontsize=9, color=INK2)
        ax.set_title(f"{title} chosen by the agent (moving average, {window} iterations)", fontsize=9.5, color=INK)
        axis_style(ax)
    fig.suptitle(f"{AGENT_LABEL}, {k}-iteration budget: which actions it uses over the reconstruction "
                 "(10 held-out frames)", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150, facecolor="white")
    plt.close(fig)


def test_figure(out: Path, fig_path: Path, metric: str = "psnr", band: str = "agent", svg: bool = False,
                suptitle: bool = True, figsize: tuple[float, float] = (15, 8.6), hspace: float = 0.6,
                wspace: float = 0.42, frame_ticks: bool = True) -> None:
    """Whole-test version of the action figure: mean PSNR (or SSIM) curves and the agent's actions on every frame.

    band: ± 1 std band for the agent ("agent"), every method ("all") or none; svg: also write fig_path as .svg;
    suptitle: False for paper figures. Method labels go through DISPLAY_NAMES."""
    from matplotlib.colors import ListedColormap

    summary = json.loads((out / "scores.json").read_text(encoding="utf-8"))
    k = summary["iterations"]
    traces = {DISPLAY_NAMES.get(label, label): curves
              for label, curves in summary["traces_all_ssim" if metric == "ssim" else "traces_all"].items()}
    fmt, name = (".3f", "SSIM") if metric == "ssim" else (".2f", "PSNR")
    frames = sorted(int(f) for f in traces[AGENT_LABEL])
    acts = {f: json.loads((out / "apr" / f"frame_{f:03d}_actions.json").read_text(encoding="utf-8")) for f in frames}

    fig = plt.figure(figsize=figsize, facecolor="white")
    gs = fig.add_gridspec(4, 2, width_ratios=[1.0, 1.1], height_ratios=[1.6, 1.6, 1, 1], hspace=hspace, wspace=wspace)
    ax = fig.add_subplot(gs[:, 0])
    ends = []
    for label, per_frame in traces.items():
        curves = np.array([[v for _, v in per_frame[str(f)]] for f in frames])
        its = [it for it, _ in per_frame[str(frames[0])]]
        mean = curves.mean(axis=0)
        is_apr = label == AGENT_LABEL
        if band == "all" or (band == "agent" and is_apr):
            sd = curves.std(axis=0)
            ax.fill_between(its, mean - sd, mean + sd, color=METHOD_COLORS[label], alpha=0.15 if is_apr else 0.1,
                            linewidth=0)
        ax.plot(its, mean, color=METHOD_COLORS[label], linewidth=2.4 if is_apr else 1.5)
        ends.append((mean[-1], f"{label} {mean[-1]:{fmt}}", METHOD_COLORS[label]))
    end_labels(ax, ends, k)
    ax.set_xlim(0, k * 1.4)
    ax.set_xlabel("iteration", fontsize=9, color=INK2)
    ax.set_ylabel("magnitude SSIM" if metric == "ssim" else "magnitude PSNR (dB)", fontsize=9, color=INK2)
    note = {"all": "\n(band: each method ± 1 std across frames)", "none": "",
            "agent": f"\n(band: {AGENT_LABEL} ± 1 std across frames)"}[band]
    ax.set_title(f"Magnitude {name} vs iteration, mean over the {len(frames)} test frames{note}", fontsize=10,
                 color=INK)
    axis_style(ax)

    for row, field, colors, labels, name in ((0, "solver", TEMPLATE_COLORS, TEMPLATE_LABELS, "template"),
                                             (1, "prior", PRIOR_COLORS, PRIOR_LABELS, "prior")):
        ax = fig.add_subplot(gs[row, 1])
        cats = list(colors)
        grid = np.array([[cats.index(a[field]) for a in acts[f]] for f in frames])
        ax.imshow(grid, aspect="auto", interpolation="nearest", cmap=ListedColormap([colors[c] for c in cats]),
                  vmin=-0.5, vmax=len(cats) - 0.5, extent=(0.5, grid.shape[1] + 0.5, len(frames) - 0.5, -0.5))
        if frame_ticks:
            ax.set_yticks(range(len(frames)))
            ax.set_yticklabels([str(f) for f in frames], fontsize=7, color=INK2)
            ax.set_ylabel(f"{name}\n(test frame)", fontsize=8.5, color=INK)
        else:  # small print figures: one row per frame, unlabeled
            ax.set_yticks([])
            ax.set_ylabel(f"{name}\n({len(frames)} test frames)", fontsize=8.5, color=INK)
        ax.tick_params(axis="x", labelsize=8, colors=INK2)
        share = {c: 100 * float(np.mean(grid == i)) for i, c in enumerate(cats)}
        handles = [plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in cats]
        ax.legend(handles, [f"{labels[c]} ({share[c]:.0f}%)" for c in cats], loc="upper left",
                  bbox_to_anchor=(1.005, 1.0), frameon=False, fontsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
    flat = [(i + 1, a) for f in frames for i, a in enumerate(acts[f])]
    ax = fig.add_subplot(gs[2, 1])
    for t, c in TEMPLATE_COLORS.items():
        pts = [(i, a["step_size"]) for i, a in flat if a["solver"] == t]
        if pts:  # a template outside the agent's library (B12: no RPI) is never chosen
            ax.scatter(*zip(*pts), s=2, color=c, alpha=0.35, linewidths=0, label=TEMPLATE_LABELS[t])
    ax.set_yscale("log")
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylabel("step control", fontsize=8.5, color=INK2)
    ax.set_title("Step-size control, all frames, colored by template (RPI: learning rate = 0.03 x control)",
                 fontsize=8.5, color=INK)
    axis_style(ax)
    ax = fig.add_subplot(gs[3, 1])
    for p in ("tv_legacy", "drunet_legacy"):
        pts = [(i, a["prior_strength"]) for i, a in flat if a["prior"] == p]
        if pts:
            ax.scatter(*zip(*pts), s=2, color=PRIOR_COLORS[p], alpha=0.35, linewidths=0, label=PRIOR_LABELS[p])
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylabel("prior strength", fontsize=8.5, color=INK2)
    ax.set_xlabel("iteration", fontsize=9, color=INK2)
    ax.set_title("Prior strength when a prior is applied, all frames (TV / DRUNet)", fontsize=8.5, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.005, 1.0), markerscale=4)
    axis_style(ax)
    if suptitle:
        fig.suptitle(f"{AGENT_LABEL} on the {len(frames)} held-out test frames, {k} iterations: reconstruction "
                     "progress and the actions it chooses (stochastic policy)", fontsize=10.5, color=INK)
    fig.savefig(fig_path, dpi=150, facecolor="white", bbox_inches="tight")
    if svg:
        fig.savefig(fig_path.with_suffix(".svg"), facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    global plt, AGENT_LABEL
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--trace-frame", type=int, default=168)
    parser.add_argument("--frames", type=int, nargs="+", default=[168, 6, 250], help="Rows of the magnitude figure.")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--trace-ssim", action="store_true", help="With --trace-all: also SSIM trajectories.")
    parser.add_argument("--trace-all", action="store_true",
                        help="Keep PSNR trajectories of every test frame (whole-test action figure).")
    parser.add_argument("--agent-checkpoint", default=AGENTS[0][1], help="Agent checkpoint, relative to real_data/runs.")
    parser.add_argument("--agent-label", default=AGENT_LABEL)
    parser.add_argument("--tag", default="", help="Suffix of the output folder and figure names (e.g. v4).")
    parser.add_argument("--reuse-from", default=None,
                        help="Run folder (relative to real_data/runs, same budget) whose random-switching and baseline "
                             "results are reused; only the agent is run.")
    parser.add_argument("--allowed-solvers", nargs="+", default=None,
                        help="Hide the other templates of the agent's library (e.g. B12 without RAAR/ADMM).")
    parser.add_argument("--save-best", action="store_true",
                        help="With --trace-all: also save each method's best iterate (<method>_best/, oracle stopping).")
    parser.add_argument("--band", choices=["agent", "all", "none"], default="agent",
                        help="Whole-test figure: ± 1 std band for the agent, every method, or none.")
    parser.add_argument("--svg", action="store_true", help="Whole-test figure: also save as .svg.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    AGENT_LABEL = args.agent_label
    AGENTS[0] = ("apr", args.agent_checkpoint, AGENT_LABEL)
    METHOD_COLORS[AGENT_LABEL] = METHOD_COLORS.pop("APR (retrained)")
    tag = f"_{args.tag}" if args.tag else ""
    out = RUNS / f"real_data_budget{args.iterations}{tag}"
    if not args.plot_only:
        run(args, out)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: F811

    import real_data_figure

    figures = RUNS / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rel = out.relative_to(RUNS).as_posix()
    other = args.reuse_from or rel
    methods = [(f"{rel}/apr", AGENT_LABEL), (f"{other}/af_tv", "AF + TV"), (f"{other}/random", "Random switching"),
               (f"{other}/unrolled_raf_rebuttal", "Unrolled RAF"), (f"{other}/af", "AF"),
               (f"{other}/rpi_adam", "RPI Adam")]
    real_data_figure.magnitude_figure(
        args.frames, figures / f"magnitude_{args.iterations}{tag}.png", methods=methods,
        title=f"CXIDB-175 held-out frames after {args.iterations} iterations (flat start; titles: magnitude PSNR / SSIM)")
    trace_figure(out, figures / f"actions_frame{args.trace_frame}_{args.iterations}{tag}.png")
    usage_figure(out, figures / f"actions_all_{args.iterations}{tag}.png")
    stored = json.loads((out / "scores.json").read_text(encoding="utf-8"))
    if stored.get("traces_all"):
        test_figure(out, figures / f"actions_test_{args.iterations}{tag}.png", band=args.band, svg=args.svg)
    if stored.get("traces_all_ssim"):
        test_figure(out, figures / f"actions_test_{args.iterations}{tag}_ssim.png", metric="ssim",
                    band=args.band, svg=args.svg)
    summary = json.loads((out / "scores.json").read_text(encoding="utf-8"))
    for label, m in summary["mean"].items():
        print(f"{label:18s} magnitude PSNR {m['magnitude_psnr_db']:.2f}  SSIM {m['magnitude_ssim']:.3f}  "
              f"phase {m['phase_rms_glass_rad']:.3f}")
    print("figures in", figures)


plt = None

if __name__ == "__main__":
    main()
