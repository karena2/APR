from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from itertools import product

import torch

from benchmark import SAMPLE_PRESETS, SUITE_PRESETS, _benchmark_run_name, _phase2_metrics, _run_single_benchmark
from reconstruct import _build_config, build_parser as build_reconstruct_parser
from utils.common import get_dtypes
from utils.io import write_json


TUNING_PRESETS: dict[str, dict[str, list[object]]] = {
    "solver_core": {
        "max_iters": [50, 100, 150],
        "step_size": [10.0, 100.0, 1000.0],
    },
    "solver_iters": {
        "max_iters": [50, 100, 150, 300],
    },
    "solver_quick": {
        "max_iters": [50, 100],
        "step_size": [10.0, 100.0, 1000.0],
        "raar_beta": [0.5, 0.75, 0.9],
        "taf_gamma": [0.5, 0.7],
    },
    "solver_full": {
        "max_iters": [50, 100, 150, 300],
        "step_size": [10.0, 50.0, 100.0, 500.0, 1000.0],
        "raar_beta": [0.5, 0.75, 0.9],
        "taf_gamma": [0.4, 0.7, 1.0],
    },
    "init_robust": {
        "init_robust_truncated_p": [2.0, 3.0, 4.0],
        "init_truncated_sigma": [0.5, 1.0, 1.5],
    },
    "prior_strength": {
        "prior_strength": [0.0, 0.01, 0.02, 0.05],
    },
    "phase2_quick": {
        "raar_beta": [0.5, 0.75, 0.9],
        "step_size": [10.0, 100.0],
        "taf_gamma": [0.5, 0.7],
        "prior_strength": [0.01, 0.02, 0.05],
        "max_iters": [50, 100],
    },
}

SOLVER_RELEVANT_GRID_KEYS: dict[str, set[str]] = {
    "ap": {
        "max_iters",
        "prior_strength",
        "init_truncated_spectral_alpha",
        "init_robust_truncated_p",
        "init_truncated_sigma",
    },
    "raar": {
        "max_iters",
        "raar_beta",
        "prior_strength",
        "init_truncated_spectral_alpha",
        "init_robust_truncated_p",
        "init_truncated_sigma",
    },
    "wirtinger_flow": {
        "max_iters",
        "step_size",
        "prior_strength",
        "init_truncated_spectral_alpha",
        "init_robust_truncated_p",
        "init_truncated_sigma",
    },
    "taf": {
        "max_iters",
        "step_size",
        "taf_gamma",
        "prior_strength",
        "init_truncated_spectral_alpha",
        "init_robust_truncated_p",
        "init_truncated_sigma",
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = build_reconstruct_parser()
    parser.description = "Grid tuning CLI for the rebuilt CDP framework."
    parser.add_argument("--sample-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--sample-preset", type=str, default=None, choices=sorted(SAMPLE_PRESETS))
    parser.add_argument("--summary-name", type=str, default="tuning_summary")
    parser.add_argument("--tuning-preset", type=str, default=None, choices=sorted(TUNING_PRESETS))
    parser.add_argument("--suite-preset", type=str, default=None, choices=sorted(SUITE_PRESETS))
    parser.add_argument("--compare-inits", nargs="+", default=None)
    parser.add_argument("--compare-solvers", nargs="+", default=None)
    parser.add_argument("--compare-priors", nargs="+", default=None)
    parser.add_argument("--compare-likelihoods", nargs="+", default=None)
    parser.add_argument("--save-run-artifacts", action="store_true")
    parser.add_argument("--grid-raar-beta", nargs="+", type=float, default=None)
    parser.add_argument("--grid-taf-gamma", nargs="+", type=float, default=None)
    parser.add_argument("--grid-max-iters", nargs="+", type=int, default=None)
    parser.add_argument("--grid-step-size", nargs="+", type=float, default=None)
    parser.add_argument("--grid-prior-strength", nargs="+", type=float, default=None)
    parser.add_argument("--grid-init-truncated-spectral-alpha", nargs="+", type=float, default=None)
    parser.add_argument("--grid-init-robust-truncated-p", nargs="+", type=float, default=None)
    parser.add_argument("--grid-init-truncated-p", nargs="+", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--grid-init-truncated-sigma", nargs="+", type=float, default=None)
    return parser


def _collect_grid(args) -> dict[str, list[object]]:
    deprecated_grid_init_truncated_p = args.grid_init_truncated_p
    init_truncated_spectral_alpha = args.grid_init_truncated_spectral_alpha
    if init_truncated_spectral_alpha is None and deprecated_grid_init_truncated_p is not None:
        init_truncated_spectral_alpha = deprecated_grid_init_truncated_p
    init_robust_truncated_p = args.grid_init_robust_truncated_p
    if init_robust_truncated_p is None and deprecated_grid_init_truncated_p is not None:
        init_robust_truncated_p = deprecated_grid_init_truncated_p
    grid = {
        "raar_beta": args.grid_raar_beta,
        "taf_gamma": args.grid_taf_gamma,
        "max_iters": args.grid_max_iters,
        "step_size": args.grid_step_size,
        "prior_strength": args.grid_prior_strength,
        "init_truncated_spectral_alpha": init_truncated_spectral_alpha,
        "init_robust_truncated_p": init_robust_truncated_p,
        "init_truncated_sigma": args.grid_init_truncated_sigma,
    }
    grid = {key: value for key, value in grid.items() if value is not None}
    if args.tuning_preset is not None:
        preset = TUNING_PRESETS[str(args.tuning_preset)]
        for key, values in preset.items():
            grid.setdefault(key, list(values))
    return grid


def _iter_cfgs(cfg, grid: dict[str, list[object]]):
    if not grid:
        yield "base", cfg
        return
    names = list(grid.keys())
    values = [grid[name] for name in names]
    for combo in product(*values):
        updates = {name: value for name, value in zip(names, combo)}
        run_cfg = replace(cfg, **updates)
        run_name = "__".join(f"{key}={value}" for key, value in updates.items())
        yield run_name, run_cfg


def _grid_for_solver(solver_name: str, grid: dict[str, list[object]]) -> dict[str, list[object]]:
    relevant = SOLVER_RELEVANT_GRID_KEYS.get(str(solver_name), set(grid.keys()))
    return {key: value for key, value in grid.items() if key in relevant}


def _resolve_compare_axes(args, cfg) -> tuple[list[str], list[str], list[str], list[str]]:
    compare_inits = args.compare_inits or [cfg.init]
    compare_solvers = args.compare_solvers or [cfg.solver]
    compare_priors = args.compare_priors or [cfg.prior]
    compare_likelihoods = args.compare_likelihoods or [cfg.likelihood]

    if args.suite_preset is not None:
        preset = SUITE_PRESETS[str(args.suite_preset)]
        compare_inits = preset.get("compare_inits", compare_inits)
        compare_solvers = preset.get("compare_solvers", compare_solvers)
        compare_priors = preset.get("compare_priors", compare_priors)
        compare_likelihoods = preset.get("compare_likelihoods", compare_likelihoods)

    return compare_inits, compare_solvers, compare_priors, compare_likelihoods


def _apply_suite_preset_overrides(args, cfg):
    if args.suite_preset is None:
        return cfg
    preset = SUITE_PRESETS[str(args.suite_preset)]
    override_keys = {
        key: value
        for key, value in preset.items()
        if not str(key).startswith("compare_")
    }
    if not override_keys:
        return cfg
    return replace(cfg, **override_keys)


def _score_summary(summary: dict[str, object]) -> tuple[float, float]:
    phase2 = _phase2_metrics(summary.get("mean_final_loss"), summary.get("mean_final_psnr_db"))
    psnr = float(phase2["phase2_score"])
    final_loss = summary.get("mean_final_loss")
    loss = float(final_loss if final_loss is not None else float("inf"))
    return psnr, loss


def _write_csv(rows: list[dict[str, object]], path) -> None:
    fieldnames = [
        "rank",
        "run_name",
        "base_run_name",
        "init",
        "solver",
        "raar_beta",
        "taf_gamma",
        "max_iters",
        "prior",
        "likelihood",
        "mean_init_psnr_db",
        "mean_final_psnr_db",
        "mean_best_psnr_db",
        "mean_final_psnr_gain_db",
        "mean_final_loss",
        "phase2_score",
        "phase2_flag",
        "grid_updates",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(rows, start=1):
            writer.writerow({"rank": idx, **{key: row.get(key) for key in fieldnames if key != "rank"}})


def main() -> None:
    args = build_parser().parse_args()
    cfg = _build_config(args)
    cfg = _apply_suite_preset_overrides(args, cfg)
    grid = _collect_grid(args)
    compare_inits, compare_solvers, compare_priors, compare_likelihoods = _resolve_compare_axes(args, cfg)

    device = torch.device("cuda" if cfg.device == "cuda" and torch.cuda.is_available() else "cpu")
    dtype, cdtype = get_dtypes(cfg.precision)
    sample_indices = list(SAMPLE_PRESETS[str(args.sample_preset)]) if args.sample_preset is not None else [int(idx) for idx in args.sample_indices]

    rows: list[dict[str, object]] = []
    details: list[dict[str, object]] = []
    rows_by_solver: dict[str, list[dict[str, object]]] = {str(solver_name): [] for solver_name in compare_solvers}
    details_by_solver: dict[str, list[dict[str, object]]] = {str(solver_name): [] for solver_name in compare_solvers}
    for init_name, solver_name, prior_name, likelihood_name in product(
        compare_inits, compare_solvers, compare_priors, compare_likelihoods
    ):
        base_cfg = replace(
            cfg,
            init=str(init_name),
            solver=str(solver_name),
            prior=str(prior_name),
            likelihood=str(likelihood_name),
        )
        solver_grid = _grid_for_solver(str(solver_name), grid)
        base_run_name = _benchmark_run_name(base_cfg)
        for tune_name, run_cfg in _iter_cfgs(base_cfg, solver_grid):
            run_name = base_run_name if tune_name == "base" else f"{base_run_name}__{tune_name}"
            summary = _run_single_benchmark(
                run_cfg,
                device,
                dtype,
                cdtype,
                sample_indices,
                save_run_artifacts=args.save_run_artifacts,
            )
            summary["run_name"] = run_name
            summary["base_run_name"] = base_run_name
            summary["grid_updates"] = tune_name
            summary["solver_grid"] = solver_grid
            details.append(summary)
            details_by_solver[str(solver_name)].append(summary)
            row = {
                "run_name": run_name,
                "base_run_name": base_run_name,
                "init": run_cfg.init,
                "solver": run_cfg.solver,
                "raar_beta": run_cfg.raar_beta,
                "taf_gamma": run_cfg.taf_gamma,
                "max_iters": run_cfg.max_iters,
                "prior": run_cfg.prior,
                "likelihood": run_cfg.likelihood,
                "mean_init_psnr_db": summary["mean_init_psnr_db"],
                "mean_final_psnr_db": summary["mean_final_psnr_db"],
                "mean_best_psnr_db": summary["mean_best_psnr_db"],
                "mean_final_psnr_gain_db": summary["mean_final_psnr_gain_db"],
                "mean_final_loss": summary["mean_final_loss"],
                "grid_updates": tune_name,
                **_phase2_metrics(summary["mean_final_loss"], summary["mean_final_psnr_db"]),
            }
            rows.append(row)
            rows_by_solver[str(solver_name)].append(row)

    rows.sort(key=lambda row: (_score_summary(row)[0], -_score_summary(row)[1]), reverse=True)
    ranked_rows_by_solver: dict[str, list[dict[str, object]]] = {}
    for solver_name, solver_rows in rows_by_solver.items():
        solver_rows.sort(key=lambda row: (_score_summary(row)[0], -_score_summary(row)[1]), reverse=True)
        ranked_rows_by_solver[solver_name] = solver_rows

    report = {
        "base_config": cfg.__dict__,
        "profile": args.profile,
        "tuning_preset": args.tuning_preset,
        "suite_preset": args.suite_preset,
        "suite_preset_overrides": {
            key: value
            for key, value in (SUITE_PRESETS[str(args.suite_preset)].items() if args.suite_preset is not None else [])
            if not str(key).startswith("compare_")
        },
        "grid": grid,
        "device_resolved": str(device),
        "sample_preset": args.sample_preset,
        "sample_indices": sample_indices,
        "compare_inits": compare_inits,
        "compare_solvers": compare_solvers,
        "compare_priors": compare_priors,
        "compare_likelihoods": compare_likelihoods,
        "solver_grids": {solver_name: _grid_for_solver(solver_name, grid) for solver_name in compare_solvers},
        "ranked_runs": rows,
        "ranked_runs_by_solver": ranked_rows_by_solver,
        "details": details,
        "details_by_solver": details_by_solver,
    }

    json_path = cfg.save_path / f"{args.summary_name}.json"
    csv_path = cfg.save_path / f"{args.summary_name}.csv"
    write_json(report, json_path)
    _write_csv(rows, csv_path)
    for solver_name, solver_rows in ranked_rows_by_solver.items():
        solver_csv_path = cfg.save_path / f"{args.summary_name}__{solver_name}.csv"
        _write_csv(solver_rows, solver_csv_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
