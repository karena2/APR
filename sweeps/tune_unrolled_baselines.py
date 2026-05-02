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
    parser = argparse.ArgumentParser(description="Tune B8/B9/B10 learned unrolled baselines.")
    parser.add_argument("--methods", type=str, default="B8,B9,B10")
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/tune_unrolled")
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--continue-on-error", action="store_true")
    return parser


def common_args(args: argparse.Namespace, save_dir: Path) -> list[str]:
    return [
        "--data-dir",
        args.data_dir,
        "--split",
        args.split,
        "--train-split",
        args.train_split,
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
        "--retrain",
    ]


def trials() -> list[Trial]:
    out: list[Trial] = []

    for layers, epochs, lr, data_w, train_n in [
        (8, 10, "0.002", "0.02", 32),
        (12, 5, "0.002", "0.02", 32),
        (8, 5, "0.001", "0.02", 32),
        (8, 5, "0.002", "0.0", 32),
        (8, 5, "0.002", "0.05", 32),
        (12, 8, "0.001", "0.02", 32),
    ]:
        out.append(
            Trial(
                "B8",
                "baselines/B8A_unrolled_raf.py",
                f"L{layers}_E{epochs}_lr{lr}_dw{data_w}_N{train_n}",
                (
                    "--num-layers",
                    str(layers),
                    "--train-epochs",
                    str(epochs),
                    "--train-lr",
                    lr,
                    "--train-data-weight",
                    data_w,
                    "--max-train-samples",
                    str(train_n),
                ),
            )
        )

    for layers, epochs, lr, data_w, train_n in [
        (4, 5, "0.002", "0.02", 32),
        (8, 10, "0.002", "0.02", 32),
        (12, 5, "0.002", "0.02", 32),
        (8, 5, "0.001", "0.02", 32),
        (8, 5, "0.002", "0.0", 32),
    ]:
        out.append(
            Trial(
                "B10",
                "baselines/B10A_hionet_ap.py",
                f"L{layers}_E{epochs}_lr{lr}_dw{data_w}_N{train_n}",
                (
                    "--num-layers",
                    str(layers),
                    "--train-epochs",
                    str(epochs),
                    "--train-lr",
                    lr,
                    "--train-data-weight",
                    data_w,
                    "--max-train-samples",
                    str(train_n),
                ),
            )
        )

    for layers, epochs, lr, data_w, train_n in [
        (10, 20, "0.001", "0.02", 64),
        (16, 20, "0.001", "0.02", 64),
        (16, 20, "0.002", "0.02", 64),
        (16, 20, "0.001", "0.0", 64),
        (20, 30, "0.001", "0.02", 64),
    ]:
        out.append(
            Trial(
                "B9",
                "baselines/B9A_unrolled_mask_pr.py",
                f"L{layers}_E{epochs}_lr{lr}_dw{data_w}_N{train_n}",
                (
                    "--num-layers",
                    str(layers),
                    "--train-epochs",
                    str(epochs),
                    "--train-lr",
                    lr,
                    "--train-data-weight",
                    data_w,
                    "--max-train-samples",
                    str(train_n),
                ),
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
        "init_mean_psnr": float(report["summary"]["init_phase_psnr_db_mean"]),
        "config": report["config"],
        "learning": report.get("learning", {}),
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
    selected = [trial for trial in trials() if trial.method.upper() in requested]
    base_dir = Path(args.save_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for trial in selected:
        try:
            results.append(run_trial(trial, args, base_dir))
        except subprocess.CalledProcessError as exc:
            if not args.continue_on_error:
                raise
            results.append(
                {
                    "method": trial.method,
                    "tag": trial.tag,
                    "script": trial.script,
                    "args": list(trial.args),
                    "error": f"exit code {exc.returncode}",
                }
            )
    with (base_dir / "tuning_results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print("\nBest by method")
    for method in sorted({row["method"] for row in results}):
        valid = [row for row in results if row["method"] == method and "mean_psnr" in row]
        if not valid:
            print(f"{method}: no successful trials")
            continue
        best = max(valid, key=lambda row: float(row["mean_psnr"]))
        print(
            f"{method}: {best['tag']} mean_psnr={best['mean_psnr']:.4f} "
            f"max_psnr={best['max_psnr']:.4f} args={' '.join(best['args'])}"
        )


if __name__ == "__main__":
    main()
