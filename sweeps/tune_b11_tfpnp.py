from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)


@dataclass(frozen=True)
class Trial:
    label: str
    args: tuple[str, ...]


def common_args(args: argparse.Namespace, save_dir: Path) -> list[str]:
    return [
        "--data-dir",
        args.data_dir,
        "--split",
        args.split,
        "--image-size",
        str(args.image_size),
        "--num-masks",
        str(args.num_masks),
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
        "--save-dir",
        str(save_dir),
        "--no-save-figures",
    ]


def trials() -> list[Trial]:
    return [
        Trial("default", ()),
        Trial("identity_iters30", ("--denoiser", "identity")),
        Trial("identity_iters1", ("--denoiser", "identity", "--max-episode-steps", "1", "--action-pack", "1")),
        Trial("identity_iters5", ("--denoiser", "identity", "--max-episode-steps", "1", "--action-pack", "5")),
        Trial("identity_iters10", ("--denoiser", "identity", "--max-episode-steps", "2", "--action-pack", "5")),
        Trial("identity_strong_mu_5", ("--denoiser", "identity", "--max-episode-steps", "1", "--action-pack", "5", "--mu-min", "0.08", "--mu-max", "2.0")),
        Trial("identity_strong_mu_10", ("--denoiser", "identity", "--max-episode-steps", "2", "--action-pack", "5", "--mu-min", "0.08", "--mu-max", "2.0")),
        Trial("low_denoise_30", ("--sigma-max", "0.25", "--denoise-mix-min", "0.0", "--denoise-mix-max", "0.04")),
        Trial(
            "low_denoise_strong_mu_5",
            (
                "--max-episode-steps",
                "1",
                "--action-pack",
                "5",
                "--mu-min",
                "0.08",
                "--mu-max",
                "2.0",
                "--sigma-max",
                "0.25",
                "--denoise-mix-min",
                "0.0",
                "--denoise-mix-max",
                "0.04",
            ),
        ),
        Trial(
            "low_denoise_strong_mu_10",
            (
                "--max-episode-steps",
                "2",
                "--action-pack",
                "5",
                "--mu-min",
                "0.08",
                "--mu-max",
                "2.0",
                "--sigma-max",
                "0.25",
                "--denoise-mix-min",
                "0.0",
                "--denoise-mix-max",
                "0.04",
            ),
        ),
        Trial("med_denoise_30", ("--sigma-max", "0.4", "--denoise-mix-min", "0.0", "--denoise-mix-max", "0.08")),
        Trial("soft_denoise_30", ("--sigma-max", "0.15", "--denoise-mix-min", "0.0", "--denoise-mix-max", "0.03")),
        Trial("more_iter_default", ("--max-episode-steps", "10", "--action-pack", "5")),
        Trial(
            "more_iter_low_denoise",
            (
                "--max-episode-steps",
                "10",
                "--action-pack",
                "5",
                "--sigma-max",
                "0.25",
                "--denoise-mix-min",
                "0.0",
                "--denoise-mix-max",
                "0.04",
            ),
        ),
        Trial(
            "strong_mu_low_denoise",
            (
                "--mu-min",
                "0.08",
                "--mu-max",
                "2.0",
                "--sigma-max",
                "0.25",
                "--denoise-mix-min",
                "0.0",
                "--denoise-mix-max",
                "0.04",
            ),
        ),
        Trial(
            "weak_mu_low_denoise",
            (
                "--mu-min",
                "0.01",
                "--mu-max",
                "0.5",
                "--sigma-max",
                "0.25",
                "--denoise-mix-min",
                "0.0",
                "--denoise-mix-max",
                "0.04",
            ),
        ),
        Trial(
            "residual_scale_low",
            (
                "--policy-residual-scale",
                "0.1",
                "--sigma-max",
                "0.25",
                "--denoise-mix-min",
                "0.0",
                "--denoise-mix-max",
                "0.04",
            ),
        ),
        Trial(
            "residual_scale_high",
            (
                "--policy-residual-scale",
                "0.4",
                "--sigma-max",
                "0.25",
                "--denoise-mix-min",
                "0.0",
                "--denoise-mix-max",
                "0.04",
            ),
        ),
    ]


def command_for(init: str, trial: Trial, args: argparse.Namespace, save_dir: Path) -> list[str]:
    script = "baselines/B11A_tfpnp.py" if init == "A" else "baselines/B11B_bregman_tfpnp.py"
    return [str(PYTHON), script, *common_args(args, save_dir), *trial.args]


def run_trial(init: str, trial: Trial, args: argparse.Namespace) -> dict[str, object]:
    save_dir = Path(args.save_root) / f"B12{init}_{trial.label}"
    command = command_for(init, trial, args, save_dir)
    result = subprocess.run(command, cwd=ROOT_DIR, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        return {
            "init": init,
            "label": trial.label,
            "status": "failed",
            "stderr": result.stderr[-2000:],
            "stdout": result.stdout[-2000:],
        }
    report = json.loads((ROOT_DIR / save_dir / "report.json").read_text(encoding="utf-8"))
    summary = report["summary"]
    return {
        "init": init,
        "label": trial.label,
        "status": "ok",
        "mean_psnr": float(summary["phase_psnr_db_mean"]),
        "init_psnr": float(summary["init_phase_psnr_db_mean"]),
        "delta_psnr": float(summary["phase_psnr_db_mean"]) - float(summary["init_phase_psnr_db_mean"]),
        "mean_re": float(summary["rel_error_phase_aligned_mean"]),
        "mean_iters": float(summary["iterations_mean"]),
        "runtime_sec": float(summary["runtime_sec_mean"]),
        "args": " ".join(trial.args),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--save-root", type=str, default="runs/sweeps/B12_tuning")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--inits", type=str, default="A,B")
    args = parser.parse_args()

    rows = []
    selected_inits = [item.strip().upper() for item in args.inits.split(",") if item.strip()]
    for init in selected_inits:
        for trial in trials():
            row = run_trial(init, trial, args)
            rows.append(row)
            if row["status"] == "ok":
                print(
                    f"B12{init} {trial.label}: psnr={row['mean_psnr']:.3f} "
                    f"delta={row['delta_psnr']:+.3f} iters={row['mean_iters']:.1f} runtime={row['runtime_sec']:.2f}s",
                    flush=True,
                )
            else:
                print(f"B12{init} {trial.label}: failed", flush=True)

    output_dir = ROOT_DIR / args.save_root
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "summary.csv"
    fieldnames = ["init", "label", "status", "mean_psnr", "init_psnr", "delta_psnr", "mean_re", "mean_iters", "runtime_sec", "args"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
