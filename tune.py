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
        "hio_beta": [0.75, 0.9],
        "amplitude_flow_gamma": [0.5, 0.7],
        "admm_rho": [0.5, 1.0],
        "phasemax_step": [0.05, 0.1],
    },
    "solver_full": {
        "max_iters": [50, 100, 150, 300],
        "step_size": [10.0, 50.0, 100.0, 500.0, 1000.0],
        "raar_beta": [0.5, 0.75, 0.9],
        "hio_beta": [0.6, 0.75, 0.9],
        "amplitude_flow_gamma": [0.4, 0.7, 1.0],
        "admm_rho": [0.25, 0.5, 1.0, 2.0],
        "phasemax_step": [0.025, 0.05, 0.1, 0.2],
    },
    "init_spectral": {
        "init_power_iters": [50, 100],
        "init_truncated_spectral_alpha": [2.0, 3.0, 4.0],
        "init_truncated_kernel_size": [1, 3],
        "init_truncated_sigma": [0.75, 1.25],
    },
    "init_robust": {
        "init_power_iters": [50, 100],
        "init_robust_truncated_p": [2.0, 3.0, 4.0],
        "init_truncated_kernel_size": [1, 3],
        "init_truncated_sigma": [0.75, 1.25],
    },
    "init_bregman": {
        "init_power_iters": [50, 100],
        "init_bregman_divergence": ["kl", "itakura_saito"],
        "init_bregman_tail": ["upper", "two_sided"],
        "init_bregman_keep_frac": [0.25, 0.5, 0.75],
        "init_bregman_clip_quantile": [0.95, 0.98],
        "init_truncated_sigma": [0.75, 1.25],
    },
    "init_weak": {
        "init_power_iters": [50, 100],
        "init_null_frac": [0.25, 0.5, 0.75],
        "init_orthogonal_frac": [0.25, 0.5, 0.75],
    },
    "init_portfolio_quick": {
        "init_power_iters": [50, 100],
        "init_truncated_spectral_alpha": [2.0, 3.0, 4.0],
        "init_robust_truncated_p": [2.0, 3.0, 4.0],
        "init_truncated_kernel_size": [1, 3],
        "init_truncated_sigma": [1.0],
        "init_null_frac": [0.25, 0.5, 0.75],
        "init_orthogonal_frac": [0.25, 0.5, 0.75],
        "init_bregman_divergence": ["kl"],
        "init_bregman_tail": ["upper"],
        "init_bregman_keep_frac": [0.25, 0.5, 0.75],
        "init_bregman_clip_quantile": [0.95, 0.98],
    },
    "init_portfolio_full": {
        "init_power_iters": [50, 100, 150],
        "init_truncated_spectral_alpha": [1.5, 2.0, 3.0, 4.0, 5.0],
        "init_robust_truncated_p": [1.5, 2.0, 3.0, 4.0, 6.0],
        "init_truncated_kernel_size": [1, 3, 5],
        "init_truncated_sigma": [0.5, 1.0, 1.5],
        "init_null_frac": [0.2, 0.35, 0.5, 0.65, 0.8],
        "init_orthogonal_frac": [0.2, 0.35, 0.5, 0.65, 0.8],
        "init_bregman_divergence": ["kl", "itakura_saito", "l2"],
        "init_bregman_tail": ["upper", "lower", "two_sided"],
        "init_bregman_keep_frac": [0.15, 0.25, 0.5, 0.75],
        "init_bregman_clip_quantile": [0.9, 0.95, 0.98, 1.0],
    },
    "prior_strength": {
        "prior_strength": [0.0, 0.01, 0.02, 0.05],
    },
    "phase2_quick": {
        "raar_beta": [0.5, 0.75, 0.9],
        "step_size": [10.0, 100.0],
        "amplitude_flow_gamma": [0.5, 0.7],
        "admm_rho": [0.5, 1.0],
        "prior_strength": [0.01, 0.02, 0.05],
        "max_iters": [50, 100],
    },
}

COMMON_INIT_GRID_KEYS = {
    "init_power_iters",
    "init_project",
}

SPECTRAL_SMOOTHING_GRID_KEYS = {
    "init_truncated_kernel_size",
    "init_truncated_sigma",
}

INIT_RELEVANT_GRID_KEYS: dict[str, set[str]] = {
    "truncated_spectral": {
        *COMMON_INIT_GRID_KEYS,
        *SPECTRAL_SMOOTHING_GRID_KEYS,
        "init_truncated_spectral_alpha",
    },
    "bregman_spectral": {
        *COMMON_INIT_GRID_KEYS,
        *SPECTRAL_SMOOTHING_GRID_KEYS,
        "init_bregman_divergence",
        "init_bregman_tail",
        "init_bregman_keep_frac",
        "init_bregman_clip_quantile",
    },
    "null_init": {
        *COMMON_INIT_GRID_KEYS,
        "init_null_frac",
    },
    "orthogonality_promoting": {
        *COMMON_INIT_GRID_KEYS,
        "init_orthogonal_frac",
    },
}

INIT_GRID_KEYS = set().union(*INIT_RELEVANT_GRID_KEYS.values())

INIT_REPORT_KEYS = [
    "init_power_iters",
    "init_project",
    "init_truncated_spectral_alpha",
    "init_robust_truncated_p",
    "init_truncated_kernel_size",
    "init_truncated_sigma",
    "init_null_frac",
    "init_orthogonal_frac",
    "init_bregman_divergence",
    "init_bregman_tail",
    "init_bregman_keep_frac",
    "init_bregman_clip_quantile",
    "init_learned_input",
]

SOLVER_RELEVANT_GRID_KEYS: dict[str, set[str]] = {
    "ap": {
        "max_iters",
        "prior_strength",
        *INIT_GRID_KEYS,
    },
    "raar": {
        "max_iters",
        "raar_beta",
        "prior_strength",
        *INIT_GRID_KEYS,
    },
    "hio": {
        "max_iters",
        "hio_beta",
        "prior_strength",
        *INIT_GRID_KEYS,
    },
    "wirtinger_flow": {
        "max_iters",
        "step_size",
        "prior_strength",
        *INIT_GRID_KEYS,
    },
    "amplitude_flow": {
        "max_iters",
        "step_size",
        "amplitude_flow_gamma",
        "prior_strength",
        *INIT_GRID_KEYS,
    },
    "admm": {
        "max_iters",
        "admm_rho",
        "prior_strength",
        *INIT_GRID_KEYS,
    },
    "pnp_admm": {
        "max_iters",
        "admm_rho",
        "prior_strength",
        *INIT_GRID_KEYS,
    },
    "phasemax": {
        "max_iters",
        "phasemax_step",
        "prior_strength",
        *INIT_GRID_KEYS,
    },
    "convex": {
        "max_iters",
        "phasemax_step",
        "prior_strength",
        *INIT_GRID_KEYS,
    },
}


def _parse_bool(value: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got '{value}'.")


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
    parser.add_argument("--grid-hio-beta", nargs="+", type=float, default=None)
    parser.add_argument("--grid-amplitude-flow-gamma", nargs="+", type=float, default=None)
    parser.add_argument("--grid-admm-rho", nargs="+", type=float, default=None)
    parser.add_argument("--grid-phasemax-step", nargs="+", type=float, default=None)
    parser.add_argument("--grid-max-iters", nargs="+", type=int, default=None)
    parser.add_argument("--grid-step-size", nargs="+", type=float, default=None)
    parser.add_argument("--grid-prior-strength", nargs="+", type=float, default=None)
    parser.add_argument("--grid-init-power-iters", nargs="+", type=int, default=None)
    parser.add_argument("--grid-init-project", nargs="+", type=_parse_bool, default=None)
    parser.add_argument("--grid-init-truncated-spectral-alpha", nargs="+", type=float, default=None)
    parser.add_argument("--grid-init-robust-truncated-p", nargs="+", type=float, default=None)
    parser.add_argument("--grid-init-truncated-p", nargs="+", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--grid-init-truncated-kernel-size", nargs="+", type=int, default=None)
    parser.add_argument("--grid-init-truncated-sigma", nargs="+", type=float, default=None)
    parser.add_argument("--grid-init-null-frac", nargs="+", type=float, default=None)
    parser.add_argument("--grid-init-orthogonal-frac", nargs="+", type=float, default=None)
    parser.add_argument(
        "--grid-init-bregman-divergence",
        nargs="+",
        default=None,
        choices=["kl", "poisson", "itakura_saito", "l2"],
    )
    parser.add_argument(
        "--grid-init-bregman-tail",
        nargs="+",
        default=None,
        choices=["upper", "lower", "two_sided"],
    )
    parser.add_argument("--grid-init-bregman-keep-frac", nargs="+", type=float, default=None)
    parser.add_argument("--grid-init-bregman-clip-quantile", nargs="+", type=float, default=None)
    parser.add_argument(
        "--grid-init-learned-input",
        nargs="+",
        default=None,
        choices=["log_intensity", "sqrt_intensity", "intensity"],
    )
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
        "hio_beta": args.grid_hio_beta,
        "amplitude_flow_gamma": args.grid_amplitude_flow_gamma,
        "admm_rho": args.grid_admm_rho,
        "phasemax_step": args.grid_phasemax_step,
        "max_iters": args.grid_max_iters,
        "step_size": args.grid_step_size,
        "prior_strength": args.grid_prior_strength,
        "init_power_iters": args.grid_init_power_iters,
        "init_project": args.grid_init_project,
        "init_truncated_spectral_alpha": init_truncated_spectral_alpha,
        "init_robust_truncated_p": init_robust_truncated_p,
        "init_truncated_kernel_size": args.grid_init_truncated_kernel_size,
        "init_truncated_sigma": args.grid_init_truncated_sigma,
        "init_null_frac": args.grid_init_null_frac,
        "init_orthogonal_frac": args.grid_init_orthogonal_frac,
        "init_bregman_divergence": args.grid_init_bregman_divergence,
        "init_bregman_tail": args.grid_init_bregman_tail,
        "init_bregman_keep_frac": args.grid_init_bregman_keep_frac,
        "init_bregman_clip_quantile": args.grid_init_bregman_clip_quantile,
        "init_learned_input": args.grid_init_learned_input,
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


def _grid_for_init(init_name: str, grid: dict[str, list[object]]) -> dict[str, list[object]]:
    relevant = INIT_RELEVANT_GRID_KEYS.get(str(init_name), set(grid.keys()))
    return {key: value for key, value in grid.items() if key in relevant}


def _grid_for_run(init_name: str, solver_name: str, grid: dict[str, list[object]]) -> dict[str, list[object]]:
    return _grid_for_init(init_name, _grid_for_solver(solver_name, grid))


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


def _init_report_values(cfg) -> dict[str, object]:
    return {key: getattr(cfg, key) for key in INIT_REPORT_KEYS}


def _write_csv(rows: list[dict[str, object]], path) -> None:
    fieldnames = [
        "rank",
        "run_name",
        "base_run_name",
        "init",
        "solver",
        "raar_beta",
        "hio_beta",
        "amplitude_flow_gamma",
        "admm_rho",
        "phasemax_step",
        "max_iters",
        "step_size",
        "prior",
        "prior_strength",
        "likelihood",
        *INIT_REPORT_KEYS,
        "mean_init_psnr_db",
        "mean_final_psnr_db",
        "mean_best_psnr_db",
        "mean_final_psnr_gain_db",
        "mean_final_loss",
        "phase2_score",
        "phase2_flag",
        "num_samples",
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
    rows_by_init: dict[str, list[dict[str, object]]] = {str(init_name): [] for init_name in compare_inits}
    details_by_init: dict[str, list[dict[str, object]]] = {str(init_name): [] for init_name in compare_inits}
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
        run_grid = _grid_for_init(str(init_name), solver_grid)
        base_run_name = _benchmark_run_name(base_cfg)
        for tune_name, run_cfg in _iter_cfgs(base_cfg, run_grid):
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
            summary["run_grid"] = run_grid
            details.append(summary)
            details_by_solver[str(solver_name)].append(summary)
            details_by_init[str(init_name)].append(summary)
            row = {
                "run_name": run_name,
                "base_run_name": base_run_name,
                "init": run_cfg.init,
                "solver": run_cfg.solver,
                "raar_beta": run_cfg.raar_beta,
                "hio_beta": run_cfg.hio_beta,
                "amplitude_flow_gamma": run_cfg.amplitude_flow_gamma,
                "admm_rho": run_cfg.admm_rho,
                "phasemax_step": run_cfg.phasemax_step,
                "max_iters": run_cfg.max_iters,
                "step_size": run_cfg.step_size,
                "prior": run_cfg.prior,
                "prior_strength": run_cfg.prior_strength,
                "likelihood": run_cfg.likelihood,
                **_init_report_values(run_cfg),
                "mean_init_psnr_db": summary["mean_init_psnr_db"],
                "mean_final_psnr_db": summary["mean_final_psnr_db"],
                "mean_best_psnr_db": summary["mean_best_psnr_db"],
                "mean_final_psnr_gain_db": summary["mean_final_psnr_gain_db"],
                "mean_final_loss": summary["mean_final_loss"],
                "num_samples": summary["num_samples"],
                "grid_updates": tune_name,
                **_phase2_metrics(summary["mean_final_loss"], summary["mean_final_psnr_db"]),
            }
            rows.append(row)
            rows_by_solver[str(solver_name)].append(row)
            rows_by_init[str(init_name)].append(row)

    rows.sort(key=lambda row: (_score_summary(row)[0], -_score_summary(row)[1]), reverse=True)
    ranked_rows_by_solver: dict[str, list[dict[str, object]]] = {}
    for solver_name, solver_rows in rows_by_solver.items():
        solver_rows.sort(key=lambda row: (_score_summary(row)[0], -_score_summary(row)[1]), reverse=True)
        ranked_rows_by_solver[solver_name] = solver_rows
    ranked_rows_by_init: dict[str, list[dict[str, object]]] = {}
    for init_name, init_rows in rows_by_init.items():
        init_rows.sort(key=lambda row: (_score_summary(row)[0], -_score_summary(row)[1]), reverse=True)
        ranked_rows_by_init[init_name] = init_rows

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
        "run_grids": {
            f"{init_name}__{solver_name}": _grid_for_run(init_name, solver_name, grid)
            for init_name, solver_name in product(compare_inits, compare_solvers)
        },
        "ranked_runs": rows,
        "ranked_runs_by_solver": ranked_rows_by_solver,
        "ranked_runs_by_init": ranked_rows_by_init,
        "details": details,
        "details_by_solver": details_by_solver,
        "details_by_init": details_by_init,
    }

    json_path = cfg.save_path / f"{args.summary_name}.json"
    csv_path = cfg.save_path / f"{args.summary_name}.csv"
    write_json(report, json_path)
    _write_csv(rows, csv_path)
    for solver_name, solver_rows in ranked_rows_by_solver.items():
        solver_csv_path = cfg.save_path / f"{args.summary_name}__{solver_name}.csv"
        _write_csv(solver_rows, solver_csv_path)
    for init_name, init_rows in ranked_rows_by_init.items():
        init_csv_path = cfg.save_path / f"{args.summary_name}__init_{init_name}.csv"
        _write_csv(init_rows, init_csv_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
