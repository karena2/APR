from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate all Baseline_final methods with one coded near-field configuration."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/ffhq256"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("ablations/runs/near_field_paper_670nm_z160mm"),
    )
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--distance-mm", type=float, default=160.0)
    parser.add_argument("--wavelength-nm", type=float, default=670.0)
    parser.add_argument("--pixel-pitch-um", type=float, default=6.5)
    parser.add_argument("--methods", type=str, default="all")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.skip_existing and any(args.output_root.rglob("comparison_table.csv")):
        print(f"Completed comparison already exists under {args.output_root}; skipping.", flush=True)
        return
    forward_model = {
        "name": "paper_angular_spectrum",
        "reference": "Jerez et al., Deep Unrolled Single Snapshot Phase Retrieval",
        "transfer_function": "exp(-j*k0*z*sqrt(1-(kx/k0)^2-(ky/k0)^2))",
        "wavelength_m": args.wavelength_nm * 1e-9,
        "pixel_pitch_m": args.pixel_pitch_um * 1e-6,
        "distance_m": args.distance_mm * 1e-3,
        "num_snapshots": 1,
        "mask_design": "uniform_phase",
        "snr_db": 30.0,
        "samples": args.samples,
        "batch_size_where_supported": args.batch_size,
        "iterations": args.iterations,
    }
    (args.output_root / "near_field_configuration.json").write_text(
        json.dumps(forward_model, indent=2), encoding="utf-8"
    )
    env = os.environ.copy()
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(CODE_DIR) + (os.pathsep + previous if previous else "")
    env["AGENTIC_NEAR_FIELD"] = "1"
    env["AGENTIC_NEAR_FIELD_WAVELENGTH_M"] = str(args.wavelength_nm * 1e-9)
    env["AGENTIC_NEAR_FIELD_PIXEL_PITCH_M"] = str(args.pixel_pitch_um * 1e-6)
    env["AGENTIC_NEAR_FIELD_DISTANCE_M"] = str(args.distance_mm * 1e-3)
    command = [
        sys.executable,
        str(ROOT / "Baseline_final.py"),
        "--data-dir", str(args.data_dir),
        "--split", "validation",
        "--save-dir", str(args.output_root),
        "--image-size", "256",
        "--num-masks", "1",
        "--mask-design", "uniform_phase",
        "--max-samples", str(args.samples),
        "--start-index", "0",
        "--seed", str(args.seed),
        "--precision", "32",
        "--device", args.device,
        "--snr-db", "30",
        "--methods", args.methods,
        "--max-iters", str(args.iterations),
        "--agent-max-iters", str(args.iterations),
        "--eval-batch-size", str(args.batch_size),
        "--parallel-methods", "1",
        "--no-train-unrolling",
    ]
    print(subprocess.list2cmdline(command), flush=True)
    if args.dry_run:
        return
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    for report_path in args.output_root.rglob("report.json"):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["forward_model"] = forward_model
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
