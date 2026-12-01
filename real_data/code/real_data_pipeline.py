"""Run the complete CXIDB-175 real-data pipeline, or selected steps of it.

Steps (in order; completed steps are skipped unless --force):

  calibrate   ptychographic probe/reference calibration (~6 min)
  rpi         cdtools RPI baseline on the held-out frames (~3 min)
  baselines   fixed amplitude flow and fixed RPI action, background model (~3 min)
  frozen      frozen B12 policy: full library and gradient-only mask (~11 min)
  finetune    PPO fine-tuning with the RPI action (~12 min per epoch, 10 epochs by default)
  evaluate    fine-tuned policy (best validation checkpoint) on the held-out frames (~6 min)
  report      summary table (real_data/runs/real_data_summary.md) and comparison figure

Usage (from the repository root, torch-env with cdtools-py):

    python real_data/code/real_data_pipeline.py                       # everything
    python real_data/code/real_data_pipeline.py --steps finetune evaluate report
    python real_data/code/real_data_pipeline.py --steps finetune --epochs 5 --force

Each step writes a log next to its results in real_data/runs/. Results to check afterwards:
    real_data/runs/real_data_summary.md            table over the 10 held-out frames
    real_data/runs/real_data_comparison.png        frame 168, all methods
    real_data/runs/real_data_finetune_rpi/history.csv   fine-tuning curve (validation PSNR per epoch)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
RUNS = ROOT / "real_data" / "runs"
PY = sys.executable

EVAL = [PY, str(CODE / "real_data_eval_agent.py"), "--background-model", "additive", "--units", "glass",
        "--init", "uniform", "--iterations", "600"]
AF = '{"solver": "amplitude_flow", "likelihood": "amplitude", "prior": "none", "step_size": 1.0}'
RPI_ACTION = '{"solver": "rpi_adam", "likelihood": "amplitude", "prior": "none", "step_size": 0.11}'


def jobs(args: argparse.Namespace) -> dict[str, list[tuple[str, list[str], Path]]]:
    """step -> list of (name, command, output marker that means 'done')."""
    finetune_dir = RUNS / f"real_data_finetune_{args.run_name}"
    eval_dir = RUNS / f"real_data_bg_finetuned_apr_{args.run_name}" if args.run_name != "rpi" else RUNS / "real_data_bg_finetuned_apr"
    finetune_cmd = [PY, str(CODE / "real_data_finetune_agent.py"), "--background-model", "additive",
                    "--add-rpi-template", "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                    "--source", args.source, "--horizon", str(args.horizon), "--out-dir", str(finetune_dir)]
    if args.allowed_solvers:
        finetune_cmd += ["--allowed-solvers", *args.allowed_solvers]
    finetuned_eval = [*EVAL, "--checkpoint", str(finetune_dir / "controller_best.pt"), "--out-dir", str(eval_dir)]
    if args.allowed_solvers:
        finetuned_eval += ["--allowed-solvers", *args.allowed_solvers]
    return {
        "calibrate": [("calibration", [PY, str(CODE / "real_data_calibrate.py"), "--epochs", "100", "100", "100"],
                       RUNS / "real_data_calibration" / "calibration.npz")],
        "rpi": [("cdtools RPI", [PY, str(CODE / "real_data_rpi_cdtools.py"), "--iterations", "1000", "--lr", "0.02",
                                 "--out-dir", str(RUNS / "real_data_rpi_baseline")],
                 RUNS / "real_data_rpi_baseline" / "summary.json")],
        "baselines": [
            ("fixed amplitude flow", [*EVAL, "--add-rpi-template", "--fixed-action", AF,
                                      "--out-dir", str(RUNS / "real_data_bg_fixed_amplitude_flow")],
             RUNS / "real_data_bg_fixed_amplitude_flow" / "summary.json"),
            ("fixed RPI action", [*EVAL, "--add-rpi-template", "--fixed-action", RPI_ACTION,
                                  "--out-dir", str(RUNS / "real_data_bg_fixed_rpi_adam")],
             RUNS / "real_data_bg_fixed_rpi_adam" / "summary.json"),
        ],
        "frozen": [
            ("frozen APR, full library", [*EVAL, "--out-dir", str(RUNS / "real_data_bg_frozen_apr_full")],
             RUNS / "real_data_bg_frozen_apr_full" / "summary.json"),
            ("frozen APR, gradient templates", [*EVAL, "--allowed-solvers", "amplitude_flow", "unrolled_raf",
                                                "--out-dir", str(RUNS / "real_data_bg_frozen_apr_gradient_only")],
             RUNS / "real_data_bg_frozen_apr_gradient_only" / "summary.json"),
        ],
        "finetune": [("fine-tuning", finetune_cmd, finetune_dir / "controller_latest.pt")],
        "evaluate": [("fine-tuned APR", finetuned_eval, eval_dir / "summary.json")],
        "report": [("report", [PY, str(CODE / "real_data_report.py"), "--frame", "168"], None)],
    }


def run(name: str, command: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {name} ===\n{subprocess.list2cmdline(command)}\nlog: {log}", flush=True)
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as fh:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            fh.write(line)
            fh.flush()
            if line.startswith(("mean:", "[finetune] epoch", "[finetune] best", "Traceback", "|")) or "Error" in line:
                print("  " + line.rstrip(), flush=True)
        code = process.wait()
    if code:
        raise SystemExit(f"{name} failed with exit code {code}; see {log}")
    print(f"  done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps_all = ["calibrate", "rpi", "baselines", "frozen", "finetune", "evaluate", "report"]
    parser.add_argument("--steps", nargs="*", default=steps_all, choices=steps_all)
    parser.add_argument("--force", action="store_true", help="Re-run steps whose results already exist.")
    parser.add_argument("--epochs", type=int, default=10, help="Fine-tuning epochs.")
    parser.add_argument("--batch-size", type=int, default=96, help="Fine-tuning batch size.")
    parser.add_argument("--horizon", type=int, default=24, help="Fine-tuning rollout length (B12: 24).")
    parser.add_argument("--run-name", default="rpi",
                        help="Fine-tuning run name: results go to runs/real_data_finetune_<name> and the evaluation to "
                             "runs/real_data_bg_finetuned_apr_<name> (the first run, 'rpi', keeps its original folders).")
    parser.add_argument("--source", default="mixed", choices=["real", "sim", "mixed"], help="Fine-tuning data.")
    parser.add_argument("--allowed-solvers", nargs="*", default=None,
                        help="Optional solver mask for fine-tuning and its evaluation (default: full library).")
    args = parser.parse_args()

    all_jobs = jobs(args)
    for step in [s for s in steps_all if s in args.steps]:
        for name, command, marker in all_jobs[step]:
            if marker is not None and marker.exists() and not args.force:
                print(f"skip {name}: {marker.relative_to(ROOT)} exists (use --force to re-run)", flush=True)
                continue
            log = (marker.parent if marker is not None else RUNS) / f"{step}_{name.replace(' ', '_').replace(',', '')}.log"
            run(name, command, log)
    print("\nPipeline finished. Check real_data/runs/real_data_summary.md and real_data_comparison.png.", flush=True)


if __name__ == "__main__":
    main()
