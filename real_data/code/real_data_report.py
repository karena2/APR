"""Summary table of the CXIDB-175 real-data runs (scoring v2: magnitude and phase separately).

Reads the scores_v2.json files written by real_data_rescore.py (run it first; it only scores
folders that do not have one yet) and writes real_data/runs/real_data_summary.md. Every row is
scored the same way: the estimate is aligned to the reference patch, whose position is the
unrefined scan position for the held-out frames (0.5-1.5 object pixels off), then magnitude
PSNR/SSIM (real scale), phase error on glass (global phase removed), chrome/glass ratio and
complex NRMSE are computed inside the eroded probe support.

Naming: the first agent is B12 (the paper's policy, trained on simulated faces); the second agent is the
policy trained on synthetic targets measured with the real probe, background and noise (v1-v4).
Excluded by default: the early fine-tuning runs of the first agent on real frames (old setup) and the
superseded subtract-background runs. --include-all lists them too. Runs whose training saw frames of the
scan are kept and marked "UPPER BOUND" (every frame overlaps the test frames on the specimen).
The comparison figure is made by real_data_figure.py.

Usage (from the repository root):
    python real_data/code/real_data_rescore.py
    python real_data/code/real_data_report.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "real_data" / "runs"
LABELS = {
    "real_data_rpi_baseline": "RPI, cdtools (Levitan et al.; own settings, no object constraint)",
    "real_data_bg_fixed_rpi_adam": "RPI action, fixed",
    "real_data_bg_fixed_amplitude_flow": "Amplitude flow, fixed",
    "real_data_bg_frozen_apr_full": "First agent (B12) frozen, full library",
    "real_data_bg_frozen_apr_gradient_only": "First agent (B12) frozen, gradient templates",
    "real_data_first_agent_realnonneg_full": "First agent (B12) frozen, full library",
    "real_data_first_agent_realnonneg_masked": "First agent (B12) frozen, RAAR/ADMM hidden",
    "real_data_first_agent_realnonneg_masked_rpi": "First agent (B12) frozen, RAAR/ADMM hidden, RPI added (x0.03)",
    "real_data_first_agent_ft": "First agent fine-tuned on synthetic targets (scale-invariant reward)",
    "real_data_bg_trained_scratch": "Second agent v1",
    "real_data_bg_trained_scratch_no_rpi_adam": "Second agent v1, rpi_adam hidden (4 frames)",
    "real_data_trained_scratch_realnonneg": "Second agent v1, tested with real_nonneg",
    "real_data_trained_scratch_realnonneg_rpi003": "Second agent v1, real_nonneg and rpi_adam step x0.03",
    "real_data_trained_v2_realnonneg": "Second agent v2 (fine targets, measured noise, rpi step x0.03)",
    "real_data_random_policy_v2": "Random switching over the second agent's library (untrained controller, seed 0)",
    "real_data_trained_v3_h100": "Second agent v3 (100-iteration rollouts)",
    "real_data_trained_v3_epoch10": "Second agent v3, epoch 10 (not selected)",
    "real_data_trained_v4_scaled": "Second agent v4 (scale-invariant reward)",
    "real_data_second_agent_realft": "UPPER BOUND: second agent fine-tuned on real calibration frames",
    "real_data_trained_v2_deterministic_300": "Second agent v2, deterministic actions (diagnostic)",
    "real_data_trained_v2_deterministic_600": "Second agent v2, deterministic actions (diagnostic)",
    **{f"real_data_trained_v2_T{t}": f"Second agent v2, sampling temperature {t} (diagnostic)"
       for t in ("0.5", "0.25", "0.1", "0.05")},
}
BUDGET_LABELS = {  # real_data_budgetNNN/<method> folders (real_data_budget_figures.py)
    "apr": "Second agent v2",
    "random": "Random switching over the second agent's library (untrained controller, seed 0)",
    "af_tv": "Baseline: Amplitude flow + TV",
    "af_drunet": "Baseline: Amplitude flow + DRUNet",
    "af": "Baseline: Amplitude flow (RAF-type)",
    "rpi_adam": "Baseline: RPI iteration (Adam)",
    "unrolled_raf_rebuttal": "Baseline: Unrolled RAF (rebuttal B8A)",
}
TAG_LABELS = {  # real_data_budgetNNN_<tag>/apr folders whose agent is not a second agent
    "firstfrozen": "First agent (B12) frozen, RAAR/ADMM hidden",
    "firstft": "First agent fine-tuned on synthetic targets (scale-invariant reward)",
    "v3e10": "Second agent v3, epoch 10 (not selected)",
    "v4best": "Second agent v4 (rerun keeping best iterates)",
}
EXCLUDED = ("finetune", "old_subtract_background")


def iterations_for(folder: Path) -> int:
    """Iteration budget of a run: its summary.json config, a budgetNNN / _KNNN folder name, else 600."""
    summary = folder / "summary.json"
    if summary.exists():
        config = json.loads(summary.read_text(encoding="utf-8")).get("config", {})
        if config.get("iterations"):
            return int(config["iterations"])
    match = re.search(r"(?:budget|_K)(\d+)", folder.relative_to(RUNS).as_posix())
    return int(match.group(1)) if match else 600


def label_for(folder: Path, scores: dict) -> str:
    rel = re.sub(r"_K\d+$", "", folder.relative_to(RUNS).as_posix())
    if rel in LABELS:
        return LABELS[rel]
    tagged = re.fullmatch(r"real_data_budget\d+_(\w+)", folder.parent.name)  # --tag runs: the agent is the tag
    if tagged and folder.name == "apr":
        return TAG_LABELS.get(tagged.group(1), f"Second agent {tagged.group(1)}")
    if folder.parent.name.startswith("real_data_budget") and folder.name in BUDGET_LABELS:
        return BUDGET_LABELS[folder.name]
    if rel.startswith("real_data_baselines"):
        return f"Baseline: {scores.get('label', folder.name)}"
    return scores.get("label", rel)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-all", action="store_true", help="Also list leaky and superseded runs.")
    parser.add_argument("--out", type=Path, default=RUNS / "real_data_summary.md")
    args = parser.parse_args()

    rows = []
    for path in sorted(RUNS.rglob("scores_v2.json")):
        rel = path.parent.relative_to(RUNS).as_posix()
        if not args.include_all and any(tag in rel for tag in EXCLUDED):
            continue
        if re.fullmatch(r"real_data_budget\d+_\w+", path.parent.parent.name) and path.parent.name != "apr":
            continue  # baselines repeated by a --tag run of real_data_budget_figures.py (same seeds)
        s = json.loads(path.read_text(encoding="utf-8"))
        rows.append((s["object_model"], iterations_for(path.parent), -s["mean"]["magnitude_psnr_db"],
                     label_for(path.parent, s), rel, s))
    rows.sort()

    lines = [
        "Scoring v2: estimates aligned to the reference (unrefined test positions), magnitude scored with a real "
        "scale, phase scored on bare glass after removing the global phase. Reference chrome/glass ratio: about 0.07.",
        "",
        "| Method | Object model | Iterations | Frames | Magnitude PSNR (dB) | Magnitude SSIM | "
        "Phase RMS on glass (rad) | Chrome/glass | Complex NRMSE | Time (s) | Run folder |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model, iters, _, label, rel, s in rows:
        m, sd = s["mean"], s["std"]
        time_s = f"{m['time_s']:.1f}" if m.get("time_s") is not None else "-"
        lines.append(
            f"| {label} | {model} | {iters} | {s['n_frames']} | "
            f"{m['magnitude_psnr_db']:.2f} ± {sd['magnitude_psnr_db']:.2f} | "
            f"{m['magnitude_ssim']:.3f} ± {sd['magnitude_ssim']:.3f} | "
            f"{m['phase_rms_glass_rad']:.3f} ± {sd['phase_rms_glass_rad']:.3f} | {m['chrome_glass_ratio']:.3f} | "
            f"{m['complex_nrmse']:.3f} ± {sd['complex_nrmse']:.3f} | {time_s} | {rel} |"
        )
    table = "\n".join(lines)
    args.out.write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
