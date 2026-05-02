from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Trial:
    method: str
    script: str
    tag: str
    args: tuple[str, ...]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refine B3A/B4/B5 tuning near first-pass winners.")
    parser.add_argument("--methods", type=str, default="B3A,B4,B5,B6")
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/tune_remaining_stage2")
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--snr-db", type=float, default=30.0)
    return parser


def common_args(args: argparse.Namespace, save_dir: Path) -> list[str]:
    return [
        "--data-dir",
        args.data_dir,
        "--split",
        args.split,
        "--save-dir",
        str(save_dir),
        "--image-size",
        str(args.image_size),
        "--max-samples",
        str(args.max_samples),
        "--start-index",
        str(args.start_index),
        "--seed",
        str(args.seed),
        "--precision",
        str(args.precision),
        "--device",
        args.device,
        "--snr-db",
        str(args.snr_db),
        "--no-save-figures",
    ]


def trials() -> list[Trial]:
    out: list[Trial] = []
    for iters in ["300", "500", "750", "1000"]:
        out.append(
            Trial(
                "B3B",
                "baselines/B3B_bregman_raf.py",
                f"l2_step025_iters{iters}",
                ("--max-iters", iters, "--step-size", "0.25", "--init-bregman-divergence", "l2"),
            )
        )
    for step in ["0.35", "0.5", "0.75", "1.0"]:
        out.append(
            Trial(
                "B3B",
                "baselines/B3B_bregman_raf.py",
                f"l2_step{step}_iters250",
                ("--max-iters", "250", "--step-size", step, "--init-bregman-divergence", "l2"),
            )
        )

    for iters in ["3", "5", "8", "10", "15", "20"]:
        out.append(
            Trial(
                "B4",
                "baselines/B4A_robust_tv.py",
                f"lad_rho01_iters{iters}",
                ("--max-iters", iters, "--admm-rho", "0.1", "--robust-loss", "lad"),
            )
        )
    for rho in ["0.075", "0.125", "0.15", "0.2"]:
        out.append(
            Trial(
                "B4",
                "baselines/B4A_robust_tv.py",
                f"lad_rho{rho}_iters10",
                ("--max-iters", "10", "--admm-rho", rho, "--robust-loss", "lad"),
            )
        )

    for iters in ["2", "3", "4", "6", "7", "8"]:
        out.append(
            Trial(
                "B5",
                "baselines/B5A_phasemax.py",
                f"step01_iters{iters}",
                ("--max-iters", iters, "--step-size", "0.1", "--phasemax-step", "0.1"),
            )
        )
    for step in ["0.05", "0.2", "0.5", "1.0", "2.0"]:
        out.append(
            Trial(
                "B5",
                "baselines/B5A_phasemax.py",
                f"step{step}_iters5",
                ("--max-iters", "5", "--step-size", step, "--phasemax-step", step),
            )
        )

    for beta in ["0.25", "0.5", "0.75", "0.9", "0.99"]:
        out.append(
            Trial(
                "B6",
                "baselines/B6_difffpr.py",
                f"noprior_beta{beta}_iters1",
                ("--max-iters", "1", "--prior-strength", "0.0", "--raar-beta", beta, "--no-auto-download-pretrained"),
            )
        )

    return out


def read_score(report_path: Path) -> dict[str, Any]:
    with report_path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    rows = report["rows"]
    psnrs = [float(row["phase_psnr_db"]) for row in rows]
    return {
        "mean_psnr": float(report["summary"]["phase_psnr_db_mean"]),
        "max_psnr": max(psnrs),
        "mean_residual": float(report["summary"]["measurement_residual_mean"]),
        "config": report["config"],
    }


def run_trial(trial: Trial, args: argparse.Namespace, base_dir: Path) -> dict[str, Any]:
    trial_dir = base_dir / trial.method / trial.tag
    command = [sys.executable, str(ROOT_DIR / trial.script), *common_args(args, trial_dir), *trial.args]
    print(f"\n[{trial.method}] {trial.tag}", flush=True)
    subprocess.run(command, cwd=ROOT_DIR, check=True)
    result = {
        "method": trial.method,
        "tag": trial.tag,
        "script": trial.script,
        "args": list(trial.args),
        **read_score(trial_dir / "report.json"),
    }
    print(
        f"[{trial.method}] {trial.tag}: mean_psnr={result['mean_psnr']:.4f} "
        f"max_psnr={result['max_psnr']:.4f} residual={result['mean_residual']:.4f}",
        flush=True,
    )
    return result


def main() -> None:
    args = build_parser().parse_args()
    requested = {item.strip().upper() for item in args.methods.split(",") if item.strip()}
    base_dir = Path(args.save_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    results = [run_trial(trial, args, base_dir) for trial in trials() if trial.method.upper() in requested]
    with (base_dir / "tuning_results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print("\nBest by method")
    for method in sorted({row["method"] for row in results}):
        valid = [row for row in results if row["method"] == method]
        best = max(valid, key=lambda row: float(row["mean_psnr"]))
        print(
            f"{method}: {best['tag']} mean_psnr={best['mean_psnr']:.4f} "
            f"max_psnr={best['max_psnr']:.4f} args={' '.join(best['args'])}"
        )


if __name__ == "__main__":
    main()
