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


DEFAULT_MANIFEST = Path(__file__).with_name("converged_red_manifest.json")
LOCK_PATH = Path(__file__).with_name("converged_red_lock.json")
SELECTION_PATH = Path(__file__).with_name("converged_red_selection.json")
RUN_ROOT = ROOT_DIR / "runs" / "rebuttal_baselines" / "converged_red"
CONVERGENCE_TOL_DB = 0.05


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tune the Online-RED-style CDP adaptation to a validation-selected "
            "stopping horizon and compare it with a paired prior-off control."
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

    def source_paths_with_red(
        repo_root: Path,
        manifest: dict[str, Any],
    ) -> list[Path]:
        paths = set(original_source_paths(repo_root, manifest))
        paths.update(
            {
                Path(__file__).resolve(),
                repo_root / "blocks" / "solvers" / "on_red.py",
                repo_root / "blocks" / "priors" / "drunet_legacy.py",
            }
        )
        return sorted(paths)

    base.source_paths = source_paths_with_red


def enforce_convergence_gate(selection: dict[str, Any]) -> dict[str, Any]:
    method_id = "red_cdp_on"
    winner = selection["winners"][method_id]
    winner_args = dict(winner["args"])
    winner_horizon = int(winner_args["--max-iters"])
    records = selection["candidates"][method_id]

    comparison_horizon = 300 if winner_horizon == 600 else 600
    target = {**winner_args, "--max-iters": comparison_horizon}
    counterpart = next(
        (record for record in records if record["args"] == target),
        None,
    )
    if counterpart is None:
        raise RuntimeError(
            f"Missing convergence counterpart at {comparison_horizon} iterations."
        )

    winner_psnr = float(winner["phase_psnr_db_mean"])
    counterpart_psnr = float(counterpart["phase_psnr_db_mean"])
    late_gain_db = (
        winner_psnr - counterpart_psnr
        if winner_horizon == 600
        else counterpart_psnr - winner_psnr
    )
    passed = (
        late_gain_db <= CONVERGENCE_TOL_DB
        if winner_horizon == 600
        else late_gain_db <= 0.0
    )
    gate = {
        "metric": "mean validation phase PSNR",
        "selected_horizon": winner_horizon,
        "selected_psnr_db": winner_psnr,
        "comparison_horizon": comparison_horizon,
        "comparison_psnr_db": counterpart_psnr,
        "later_horizon_gain_db": late_gain_db,
        "maximum_allowed_gain_at_600_db": CONVERGENCE_TOL_DB,
        "passed": passed,
    }
    selection["convergence_gate"] = gate
    if not passed:
        raise RuntimeError(
            "Convergence gate failed: the selected RED strength/step still "
            f"gains {late_gain_db:.4f} dB at the later horizon. Extend the "
            "validation horizon before accessing the holdout."
        )
    return selection


def paired_holdout_jobs(
    manifest: dict[str, Any],
    selection: dict[str, Any],
) -> list[dict[str, Any]]:
    data = manifest["data"]
    selected_on = dict(selection["winners"]["red_cdp_on"]["args"])
    selected_off = dict(selected_on)
    selected_off["--prior-strength"] = 0.0
    selected_off["--deep-prior-pretrained"] = "none"

    jobs: list[dict[str, Any]] = []
    for method_id, method_args in (
        ("red_cdp_off", selected_off),
        ("red_cdp_on", selected_on),
    ):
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
                        script="baselines/B7A_on_red.py",
                        start=int(data["holdout_start_index"]),
                        count=int(data["holdout_num_samples"]),
                        save_dir=save_dir,
                        runner_args=args,
                    ),
                }
            )
    return jobs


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
