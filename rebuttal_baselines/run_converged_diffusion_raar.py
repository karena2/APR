from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rebuttal_baselines import run_remaining_baselines as base


DEFAULT_MANIFEST = Path(__file__).with_name(
    "converged_diffusion_raar_manifest.json"
)
LOCK_PATH = Path(__file__).with_name("converged_diffusion_raar_lock.json")
SELECTION_PATH = Path(__file__).with_name(
    "converged_diffusion_raar_selection.json"
)
RUN_ROOT = (
    ROOT_DIR / "runs" / "rebuttal_baselines" / "converged_diffusion_raar"
)
CONVERGENCE_TOL_DB = 0.05


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tune a converged local diffusion-regularized RAAR adaptation on "
            "validation data, then evaluate it against a paired RAAR control. "
            "This runner does not claim to reproduce DiffFPR."
        )
    )
    parser.add_argument("stage", choices=["audit", "validate", "select", "test"])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--write-lock", action="store_true")
    parser.add_argument("--execute", action="store_true")
    return parser


def configure_base_paths() -> None:
    base.LOCK_PATH = LOCK_PATH
    base.SELECTION_PATH = SELECTION_PATH
    base.RUN_ROOT = RUN_ROOT
    original_source_paths = base.source_paths

    def source_paths_with_wrapper(
        repo_root: Path,
        manifest: dict[str, Any],
    ) -> list[Path]:
        paths = set(original_source_paths(repo_root, manifest))
        paths.add(Path(__file__).resolve())
        return sorted(paths)

    base.source_paths = source_paths_with_wrapper


def paired_holdout_jobs(
    manifest: dict[str, Any],
    selection: dict[str, Any],
) -> list[dict[str, Any]]:
    data = manifest["data"]
    winner = selection["winners"]["local_diffusion_raar"]
    selected_on = dict(winner["args"])
    selected_off = dict(selected_on)
    selected_off["--prior-strength"] = 0.0
    selected_off["--deep-prior-pretrained"] = "none"
    selected_off.pop("--no-auto-download-pretrained", None)

    jobs: list[dict[str, Any]] = []
    variants = (
        ("raar_control", selected_off),
        ("diffusion_raar_on", selected_on),
    )
    for method_id, method_args in variants:
        for seed in manifest["measurement"]["seeds"]:
            save_dir = RUN_ROOT / "holdout" / method_id / f"seed_{seed}"
            args = base.common_baseline_args(manifest, int(seed))
            base.append_args(args, method_args)
            jobs.append(
                {
                    "method": method_id,
                    "seed": int(seed),
                    "save_dir": save_dir,
                    "command": base.isolated_command(
                        script="baselines/B6_difffpr.py",
                        start=int(data["holdout_start_index"]),
                        count=int(data["holdout_num_samples"]),
                        save_dir=save_dir,
                        runner_args=args,
                    ),
                }
            )
    return jobs


def enforce_convergence_gate(selection: dict[str, Any]) -> dict[str, Any]:
    method_id = "local_diffusion_raar"
    winner = selection["winners"][method_id]
    winner_args = dict(winner["args"])
    records = selection["candidates"][method_id]

    def matching_record(horizon: int) -> dict[str, Any]:
        target = {**winner_args, "--max-iters": horizon}
        for record in records:
            if record["args"] == target:
                return record
        raise RuntimeError(
            f"Missing convergence counterpart at {horizon} iterations."
        )

    record_600 = matching_record(600)
    record_1200 = matching_record(1200)
    psnr_600 = float(record_600["phase_psnr_db_mean"])
    psnr_1200 = float(record_1200["phase_psnr_db_mean"])
    late_gain_db = psnr_1200 - psnr_600
    gate = {
        "metric": "mean validation phase PSNR",
        "psnr_600_db": psnr_600,
        "psnr_1200_db": psnr_1200,
        "late_gain_db": late_gain_db,
        "maximum_allowed_late_gain_db": CONVERGENCE_TOL_DB,
        "passed": late_gain_db <= CONVERGENCE_TOL_DB,
    }
    selection["convergence_gate"] = gate
    if not gate["passed"]:
        raise RuntimeError(
            "Convergence gate failed: the selected strength/frequency gains "
            f"{late_gain_db:.4f} dB from 600 to 1200 iterations, exceeding "
            f"{CONVERGENCE_TOL_DB:.2f} dB. Extend the validation horizon before "
            "accessing the holdout."
        )
    return selection


def main() -> None:
    args = build_parser().parse_args()
    configure_base_paths()
    manifest_path = args.manifest.resolve()
    manifest = base.load_json(manifest_path)

    if args.stage == "audit":
        lock = base.provenance_lock(ROOT_DIR, manifest_path, manifest)
        print(json.dumps(lock, indent=2))
        if args.write_lock:
            base.write_json(LOCK_PATH, lock)
            print(f"Wrote {LOCK_PATH}")
        return

    lock = base.require_lock(ROOT_DIR, manifest_path, manifest)
    if args.stage == "validate":
        base.show_or_execute(base.validation_jobs(manifest), args.execute)
        return
    if args.stage == "select":
        selection = base.select_winners(manifest, lock)
        selection = enforce_convergence_gate(selection)
        base.write_json(SELECTION_PATH, selection)
        print(
            json.dumps(
                {
                    "winners": selection["winners"],
                    "convergence_gate": selection["convergence_gate"],
                },
                indent=2,
            )
        )
        print(f"Wrote {SELECTION_PATH}")
        return

    selection = base.require_selection(manifest, lock)
    base.show_or_execute(paired_holdout_jobs(manifest, selection), args.execute)


if __name__ == "__main__":
    main()
