"""Final figures of the CXIDB-175 real-data experiment, written to real_data/runs/figures_final/ (PNG and SVG).

* actions_test_600            -- second agent v4 on the 10 test frames, 600 iterations: mean magnitude PSNR of every
                                 method vs iteration (no bands) and the agent's actions;
* magnitude_budgets, phase_budgets -- second agent v4 and the best baseline (AF + TV) after 300 and 600 iterations,
                                 on the two test frames where the agent leads most; the zoom (first frame) is the
                                 window where the agent's error is lowest relative to AF + TV;
* magnitude_best_iterate, phase_best_iterate -- every method at its best iterate, chosen with the reference (the
                                 same oracle stopping rule for every method), from its best run (200, 300 or 600
                                 iterations); the agent from every run, plus the second-best method at 200
                                 iterations; each panel gives the iteration. best_iterate_summary.md lists the means.
* agents_600                  -- every agent configuration in one figure: mean magnitude PSNR vs iteration (600
                                 iterations; baselines in gray, AF + TV in color) and a table of final / peak PSNR
                                 and of the templates and priors each agent picks.
* paper/actions_test_600, paper/magnitude_best_iterate, paper/phase_best_iterate -- the three figures of the
                                 paper's real-data section as PDF, with the agent labeled "Retrained APR (ours)".

Needs real_data_budget{300,600}_v4 (real_data_budget_figures.py --trace-all --trace-ssim --tag v4),
real_data_budget{200,300,600}_v4best (--trace-all --save-best --tag v4best) and, for agents_600, the runs of
real_data/run_action_figures_agents.sh.

Usage (from the repository root):
    python real_data/code/real_data_final_figures.py
    python real_data/code/real_data_final_figures.py --parts agents
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import real_data_budget_figures as B  # noqa: E402
import real_data_figure as F  # noqa: E402
from real_data_common import register_and_score  # noqa: E402

OUT = F.RUNS / "figures_final"
AGENT = "Second agent v4"
METHODS = [("apr", AGENT), ("af_tv", "AF + TV"), ("random", "Random switching"),
           ("unrolled_raf_rebuttal", "Unrolled RAF"), ("af_drunet", "AF + DRUNet"), ("af", "AF"), ("rpi_adam", "RPI Adam")]
BUDGETS = (300, 600)
BEST_BUDGETS = (200, 300, 600)  # runs with saved best iterates (real_data_budget<K>_v4best)
ZOOM = 110
# agents_600: (run folder, label); random switching and the baselines come from the v4 run (same seeds)
AGENT_RUNS = [("real_data_budget600_v4", AGENT), ("real_data_budget600_v2", "Second agent v2"),
              ("real_data_budget600_v3", "Second agent v3"), ("real_data_budget600_v3e10", "Second agent v3, epoch 10"),
              ("real_data_budget600_firstft", "First agent fine-tuned (D)"),
              ("real_data_budget600_firstfrozen", "First agent frozen (B)")]
# Reference categorical palette (slots 1-7), assigned so that curves that overlap pass the separation checks
# (validate_palette.js, pairwise); the two first agents share violet (fine-tuned solid, frozen dotted); the other
# baselines are gray. Every line carries a direct label.
AGENT_COLORS = {AGENT: "#2a78d6", "Random switching": "#eb6834", "AF + TV": "#1baf7a", "Second agent v2": "#eda100",
                "Second agent v3": "#e87ba4", "Second agent v3, epoch 10": "#008300",
                "First agent fine-tuned (D)": "#6250d6", "First agent frozen (B)": "#6250d6"}
AGENT_STYLES = {"First agent frozen (B)": ":"}
BASELINE_GRAY = "#b4b2aa"


def scores(folder: str) -> dict:
    return json.loads((F.RUNS / folder / "scores.json").read_text(encoding="utf-8"))


def frame_psnr(rows: list[dict]) -> dict:
    return {r["frame"]: r["magnitude_psnr_db"] for r in rows}


def lead_frames(n: int = 2) -> list[int]:
    """Frames where the agent's PSNR lead over AF + TV, averaged over the two budgets, is largest."""
    lead = {}
    for k in BUDGETS:
        s = scores(f"real_data_budget{k}_v4")["frames"]
        agent, tv = frame_psnr(s[AGENT]), frame_psnr(s["AF + TV"])
        for f in agent:
            lead[f] = lead.get(f, 0.0) + (agent[f] - tv[f]) / len(BUDGETS)
    ranked = sorted(lead, key=lead.get, reverse=True)
    print("lead over AF + TV (dB, mean of 300 and 600):", {f: round(lead[f], 2) for f in ranked})
    return ranked[:n]


def zoom_center(run_a: str, run_b: str, frame: int) -> tuple[int, int]:
    """Center of the window (inside the support) where run_a's magnitude error is lowest relative to run_b's."""
    a, b = F.load(run_a, frame), F.load(run_b, frame)
    ref, sup = a["reference"], a["support"].astype(bool)
    err = [uniform_filter((np.abs(register_and_score(d["estimate"], ref, sup)["aligned"]) - np.abs(ref)) ** 2 * sup,
                          size=ZOOM) for d in (a, b)]
    inside = uniform_filter(sup.astype(float), size=ZOOM) > 0.999
    gain = np.where(inside, np.log(np.maximum(err[1], 1e-30) / np.maximum(err[0], 1e-30)), -np.inf)
    return tuple(int(v) for v in np.unravel_index(np.argmax(gain), gain.shape))


def phase_grid(frames: list[int], methods: list, out: Path, title: str, notes: dict | None = None) -> None:
    """Phase on bare glass (rows: frames; columns: reference and methods), as in real_data_figure.phase_figure."""
    fig, axes = plt.subplots(len(frames), len(methods) + 1, figsize=(2.3 * (len(methods) + 1), 2.75 * len(frames)),
                             squeeze=False, facecolor="white")
    im = None
    for i, frame in enumerate(frames):
        base = F.load(methods[0][0], frame)
        ref, sup = base["reference"], base["support"].astype(bool)
        amp = np.abs(ref)
        glass = sup & (amp > 0.5 * np.percentile(amp[sup], 95))
        box = F.crop_box(sup)
        background = np.where(sup & ~glass, 0.0, np.nan)  # chrome: neutral gray, outside: white
        panels = [("Reference\n(ptychography)", ref, "")]
        for run, name in methods:
            s = register_and_score(F.load(run, frame)["estimate"], ref, sup)
            note = f"\n{notes[(run, frame)]}" if notes and (run, frame) in notes else ""
            panels.append((name, s["aligned"], f"phase error {s['phase_rms_glass_rad']:.3f} rad{note}"))
        for j, (name, z, text) in enumerate(panels):
            ax = axes[i, j]
            phase = np.angle(z * np.exp(-1j * np.angle(np.sum(z[glass]))))
            ax.imshow(background[box], cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
            im = ax.imshow(np.where(glass, phase, np.nan)[box], cmap="coolwarm", vmin=-0.5, vmax=0.5,
                           interpolation="nearest")
            ax.set_title("\n".join(t for t in ((name if i == 0 else ""), text) if t), fontsize=8.5, color=F.INK)
            F.style(ax)
        axes[i, 0].set_ylabel(f"frame {frame}" + (" (single shot)" if frame == 168 else ""), fontsize=9, color=F.INK)
    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.015)
    cbar.set_label("phase on glass (rad)", fontsize=9, color=F.INK2)
    cbar.ax.tick_params(labelsize=8, colors=F.INK2)
    fig.suptitle(title, fontsize=10.5, color=F.INK, y=1.0 + 0.02 * max(t.count("\n") for _, t in methods))
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def agent_shares(folder: Path) -> dict:
    """Share (%) of iterations, over every test frame, in which an agent picks each template and prior."""
    acts = [a for f in sorted(folder.glob("frame_*_actions.json")) for a in json.loads(f.read_text(encoding="utf-8"))]
    return {name: 100.0 * np.mean([a[field] == name for a in acts])
            for field, names in (("solver", B.TEMPLATE_LABELS), ("prior", B.PRIOR_LABELS)) for name in names}


def agents_figure(out: Path) -> None:
    """All agent configurations: mean magnitude PSNR vs iteration (600 iterations) and what each one picks."""
    curves, shares = {}, {}
    v4 = scores(AGENT_RUNS[0][0])
    for folder, label in AGENT_RUNS:
        curves[label] = scores(folder)["traces_all"][label]
        shares[label] = agent_shares(F.RUNS / folder / "apr")
    curves["Random switching"] = v4["traces_all"]["Random switching"]
    shares["Random switching"] = agent_shares(F.RUNS / AGENT_RUNS[0][0] / "random")
    baselines = {label: v4["traces_all"][label] for _, label in B.BASELINES}

    def mean_curve(per_frame):
        frames = sorted(per_frame, key=int)
        its = np.array([it for it, _ in per_frame[frames[0]]])
        return its, np.mean([[v for _, v in per_frame[f]] for f in frames], axis=0)

    fig = plt.figure(figsize=(16, 7.6), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.32)
    ax = fig.add_subplot(gs[0])
    ends, rows = [], []
    for label, per_frame in baselines.items():
        its, mean = mean_curve(per_frame)
        color = AGENT_COLORS.get(label, BASELINE_GRAY)
        ax.plot(its, mean, color=color, linewidth=1.8 if label in AGENT_COLORS else 1.2, linestyle="--")
        ends.append((mean[-1], f"{label} {mean[-1]:.2f}", color))
    for label, per_frame in curves.items():
        its, mean = mean_curve(per_frame)
        ax.plot(its, mean, color=AGENT_COLORS[label], linewidth=2.6 if label == AGENT else 1.8,
                linestyle=AGENT_STYLES.get(label, "-"), zorder=3)
        ends.append((mean[-1], f"{label} {mean[-1]:.2f}", AGENT_COLORS[label]))
        peak = int(np.argmax(mean))
        rows.append((mean[-1], label, mean[peak], int(its[peak])))
    ax.set_ylim(10, 23)
    B.end_labels(ax, ends, 600, gap_fraction=0.036)
    ax.set_xlim(0, 600 * 1.48)
    ax.set_xticks(range(0, 601, 100))
    ax.set_xlabel("iteration", fontsize=9, color=F.INK2)
    ax.set_ylabel("magnitude PSNR (dB)", fontsize=9, color=F.INK2)
    ax.set_title("Magnitude PSNR vs iteration, mean over the 10 test frames\n(solid: agents, first agent frozen "
                 "dotted; dashed: baselines)", fontsize=10, color=F.INK)
    B.axis_style(ax)

    rows.sort(reverse=True)
    share_cols = [("Amplitude\nflow", "amplitude_flow", 2.8), ("RPI\n(Adam)", "rpi_adam", 3.8),
                  ("Unrolled\nRAF", "unrolled_raf", 4.8), ("No\nprior", "none", 6.1), ("TV", "tv_legacy", 7.1),
                  ("DRUNet", "drunet_legacy", 8.1)]
    ax = fig.add_subplot(gs[1])
    ax.set_xlim(-0.6, 8.65)
    ax.set_ylim(len(rows) - 0.5, -1.7)
    ax.axis("off")
    for x, name in ((0.0, "Final\n(dB)"), (1.35, "Peak (dB)\nat iteration"), *((x, n) for n, _, x in share_cols)):
        ax.text(x, -0.95, name, ha="center", va="center", fontsize=8.5, color=F.INK)
    ax.text(3.8, -1.65, "template chosen (% of iterations)", ha="center", va="center", fontsize=8, color=F.INK2)
    ax.text(7.1, -1.65, "prior chosen (% of iterations)", ha="center", va="center", fontsize=8, color=F.INK2)
    greys = plt.get_cmap("Greys")
    for i, (final, label, peak, peak_it) in enumerate(rows):
        bold = "bold" if label == AGENT else "normal"
        ax.plot([-0.75, -0.55], [i, i], color=AGENT_COLORS[label], linewidth=2.6,
                linestyle=AGENT_STYLES.get(label, "-"), clip_on=False)
        ax.text(-0.82, i, label, ha="right", va="center", fontsize=9, color=F.INK, fontweight=bold)
        ax.text(0.0, i, f"{final:.2f}", ha="center", va="center", fontsize=9, color=F.INK, fontweight=bold)
        ax.text(1.35, i, f"{peak:.2f} at {peak_it}", ha="center", va="center", fontsize=9, color=F.INK)
        for _, key, x in share_cols:
            value = shares[label][key]
            ax.add_patch(plt.Rectangle((x - 0.48, i - 0.42), 0.96, 0.84, color=greys(0.08 + 0.72 * value / 100),
                                       linewidth=0))
            ax.text(x, i, f"{value:.0f}", ha="center", va="center", fontsize=8.5,
                    color="white" if value > 55 else F.INK)
    ax.set_title("Each agent: final and peak PSNR, and what it chooses", fontsize=10, color=F.INK, pad=14)
    fig.suptitle("CXIDB-175 held-out test frames, 600 iterations: every agent configuration (first agent = B12, "
                 "second agent = trained on the real physics)", fontsize=11, color=F.INK)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


PAPER_AGENT = "Retrained APR (ours)"


def best_iterate_figures(frames: list[int], center: tuple[int, int], out_dir: Path, exts: tuple[str, ...],
                         names: dict) -> list[str]:
    """magnitude_best_iterate and phase_best_iterate. Columns: the agent from every run (600, 300, 200 iterations),
    the second-best method of the shortest run, then every other method from its best run. names: label shown for
    a method (paper names). Returns the lines of best_iterate_summary.md."""
    runs = {k: scores(f"real_data_budget{k}_v4best") for k in BEST_BUDGETS}

    def mean_best(name: str, k: int) -> float:
        return float(np.mean([r["magnitude_psnr_db"] for r in runs[k]["best_iterate"][name]]))

    short = min(BEST_BUDGETS)
    second = max(METHODS[1:], key=lambda m: mean_best(m[1], short))
    entries = [(*METHODS[0], k, "") for k in sorted(BEST_BUDGETS, reverse=True)]
    entries.append((*second, short, f"\n(second best at {short})"))
    for key, name in METHODS[1:]:
        k = max(BEST_BUDGETS, key=lambda b: mean_best(name, b))
        if (key, name, k) not in [e[:3] for e in entries]:
            entries.append((key, name, k, ""))
    best_methods, notes, lines = [], {}, [
        "Best iterate of every method (chosen with the reference, same rule for all), from its best run; the agent "
        f"from every run and the second-best method at {short} iterations.", "",
        "| Method | Run (iterations) | Best-iterate PSNR (dB) | SSIM | Mean best iteration | Final PSNR of that run |",
        "|---|---|---|---|---|---|"]
    for key, name, k, tag in entries:
        rows = runs[k]["best_iterate"][name]
        run = f"real_data_budget{k}_v4best/{key}_best"
        limited = tag or (name == AGENT and k != max(BEST_BUDGETS))  # columns of a shorter budget say so
        shown = names.get(name, name)
        best_methods.append((run, f"{shown}\nlimited to {k} iterations{tag}" if limited else shown))
        notes |= {(run, r["frame"]): f"best at iteration {r['iteration']}" for r in rows}
        lines.append(f"| {name} | {k} | {mean_best(name, k):.2f} | {np.mean([r['magnitude_ssim'] for r in rows]):.3f} | "
                     f"{np.mean([r['iteration'] for r in rows]):.0f} | {runs[k]['mean'][name]['magnitude_psnr_db']:.2f} |")
    both(F.magnitude_figure, "magnitude_best_iterate", out_dir, exts, frames=frames, methods=best_methods,
         zoom_center=center, notes=notes,
         title="Each method's best image: the iteration with the highest PSNR (written under each image; chosen with "
               "the reference, same rule for every method)\nAF + TV, AF, AF + DRUNet and RPI Adam still improve at "
               "iteration 600, so their best image is their last one")
    both(phase_grid, "phase_best_iterate", out_dir, exts, frames=frames, methods=best_methods, notes=notes,
         title="Phase on bare glass, each method's best image (phase error and the iteration under each image)")
    return lines


def paper_figures(frames: list[int], center: tuple[int, int]) -> None:
    """The three figures of the paper's real-data section as PDF in figures_final/paper/: actions_test_600,
    magnitude_best_iterate and phase_best_iterate, identical to the PNG/SVG versions except that the agent is
    labeled with its paper name."""
    out = OUT / "paper"
    out.mkdir(exist_ok=True)
    B.DISPLAY_NAMES[AGENT] = PAPER_AGENT
    B.METHOD_COLORS[PAPER_AGENT] = B.METHOD_COLORS[AGENT]
    label, B.AGENT_LABEL = B.AGENT_LABEL, PAPER_AGENT
    B.test_figure(F.RUNS / "real_data_budget600_v4", out / "actions_test_600.pdf", band="none")
    B.AGENT_LABEL = label
    B.DISPLAY_NAMES.pop(AGENT)
    best_iterate_figures(frames, center, out, ("pdf",), {AGENT: PAPER_AGENT})


def both(draw, name: str, out_dir: Path = OUT, exts: tuple[str, ...] = ("png", "svg"), **kwargs) -> None:
    for ext in exts:
        draw(out=out_dir / f"{name}.{ext}", **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", choices=["actions", "budgets", "best", "agents", "paper"],
                        default=["actions", "budgets", "best", "agents", "paper"])
    parts = parser.parse_args().parts
    OUT.mkdir(parents=True, exist_ok=True)

    B.plt, B.AGENT_LABEL = plt, AGENT
    B.METHOD_COLORS[AGENT] = B.METHOD_COLORS.pop("APR (retrained)")
    if "actions" in parts:
        B.test_figure(F.RUNS / "real_data_budget600_v4", OUT / "actions_test_600.png", band="none", svg=True)
    if "agents" in parts:
        both(agents_figure, "agents_600")
    if not {"budgets", "best", "paper"} & set(parts):
        return

    frames = lead_frames()
    center = zoom_center("real_data_budget600_v4/apr", "real_data_budget600_v4/af_tv", frames[0])
    if "paper" in parts:
        paper_figures(frames, center)
    budget_methods = [(f"real_data_budget{k}_v4/{key}", f"{name}\n{k} iterations")
                      for k in BUDGETS for key, name in METHODS[:2]]
    if "budgets" in parts:
        both(F.magnitude_figure, "magnitude_budgets", frames=frames, methods=budget_methods, zoom_center=center,
             title="CXIDB-175 test frames where the second agent leads most: object magnitude after 300 and 600 "
                   "iterations (titles: magnitude PSNR / SSIM)")
        both(phase_grid, "phase_budgets", frames=frames, methods=budget_methods,
             title="Phase on bare glass after 300 and 600 iterations (chrome in gray: phase undefined; the "
                   "specimen's phase is flat)")
    if "best" not in parts:
        return

    lines = best_iterate_figures(frames, center, OUT, ("png", "svg"), {})
    (OUT / "best_iterate_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("figures in", OUT)


if __name__ == "__main__":
    main()
