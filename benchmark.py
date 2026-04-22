from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean

import torch

from reconstruct import _build_config
from core.operator_cdp import CDPOperator
from experiment import CDPExperiment
from utils.artifacts import save_history_plot, save_reconstruction_plot, write_history_csv
from utils.common import gen_random_gaussian_masks, get_dtypes
from utils.data import iter_phase_samples
from utils.io import ensure_parent_dir, write_json


SUITE_PRESETS: dict[str, dict[str, object]] = {
    "baseline": {
        "compare_priors": ["none", "tv_legacy", "drunet_legacy"],
        "compare_likelihoods": ["amplitude_l2"],
        "compare_refiners": ["none"],
        "prior_strength": 0.02,
    },
    "learned": {
        "compare_priors": ["drunet_legacy", "diffusion", "latent_generator"],
        "compare_likelihoods": ["amplitude_l2"],
        "compare_refiners": ["none"],
        "prior_strength": 0.02,
    },
    "likelihoods": {
        "compare_priors": ["none"],
        "compare_likelihoods": ["amplitude_l2", "poisson", "huber"],
        "compare_refiners": ["none"],
    },
    "solvers": {
        "init": "robust_spectral",
        "compare_solvers": ["ap", "raar", "wirtinger_flow", "taf"],
        "compare_priors": ["none"],
        "compare_likelihoods": ["amplitude_l2"],
        "compare_refiners": ["none"],
        "prior_strength": 0.0,
        "raar_beta": 0.75,
        "step_size": 100.0,
    },
    "refiners": {
        "init": "robust_spectral",
        "compare_solvers": ["raar"],
        "compare_priors": ["tv_legacy"],
        "compare_likelihoods": ["amplitude_l2"],
        "compare_refiners": ["none", "consensus", "langevin"],
        "prior_strength": 0.02,
        "raar_beta": 0.75,
        "refiner_steps": 10,
        "refiner_step_size": 0.01,
        "refiner_noise_std": 0.001,
        "consensus_weight_z": 1.0,
        "consensus_weight_field": 1.0,
    },
    "phase2_official": {
        "init": "robust_spectral",
        "compare_solvers": ["raar"],
        "compare_priors": ["none", "tv_legacy", "drunet_legacy"],
        "compare_likelihoods": ["amplitude_l2"],
        "compare_refiners": ["none", "consensus"],
        "prior_strength": 0.02,
        "raar_beta": 0.75,
        "refiner_steps": 10,
        "refiner_step_size": 0.01,
        "consensus_weight_z": 1.0,
        "consensus_weight_field": 1.0,
    },
}

SAMPLE_PRESETS: dict[str, list[int]] = {
    "smoke": [0],
    "phase2_small": [0, 1, 2],
    "phase2_medium": [0, 1, 2, 3, 4],
}


def build_parser() -> argparse.ArgumentParser:
    from reconstruct import build_parser as build_reconstruct_parser

    parser = build_reconstruct_parser()
    parser.description = "Batch benchmark CLI for the rebuilt CDP framework."
    parser.add_argument("--sample-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--sample-preset", type=str, default=None, choices=sorted(SAMPLE_PRESETS))
    parser.add_argument("--summary-name", type=str, default="benchmark_summary")
    parser.add_argument("--suite-preset", type=str, default=None, choices=sorted(SUITE_PRESETS))
    parser.add_argument("--compare-inits", nargs="+", default=None)
    parser.add_argument("--compare-solvers", nargs="+", default=None)
    parser.add_argument("--compare-priors", nargs="+", default=None)
    parser.add_argument("--compare-likelihoods", nargs="+", default=None)
    parser.add_argument("--compare-refiners", nargs="+", default=None)
    parser.add_argument("--save-run-artifacts", action="store_true")
    return parser


def _write_summary_csv(rows: list[dict[str, object]], path) -> None:
    fieldnames = [
        "sample_index",
        "label_name",
        "init_psnr_db",
        "final_psnr_db",
        "best_psnr_db",
        "final_psnr_gain_db",
        "refined_psnr_gain_db",
        "final_loss",
        "refined_psnr_db",
        "refined_loss",
        "history_length",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_suite_csv(rows: list[dict[str, object]], path) -> None:
    fieldnames = [
        "run_name",
        "init",
        "solver",
        "prior",
        "likelihood",
        "refiner",
        "mean_init_psnr_db",
        "mean_final_psnr_db",
        "mean_best_psnr_db",
        "mean_final_psnr_gain_db",
        "mean_refined_psnr_gain_db",
        "mean_final_loss",
        "mean_refined_psnr_db",
        "mean_refined_loss",
        "phase2_score",
        "refined_loss_ratio",
        "phase2_flag",
        "num_samples",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _slugify(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in text)


def _benchmark_run_name(cfg) -> str:
    return f"{cfg.init}__{cfg.solver}__{cfg.prior}__{cfg.likelihood}__{cfg.refiner}"


def _phase2_metrics(mean_final_loss, mean_refined_loss, mean_final_psnr_db, mean_refined_psnr_db) -> dict[str, object]:
    final_loss = None if mean_final_loss is None else float(mean_final_loss)
    refined_loss = None if mean_refined_loss is None else float(mean_refined_loss)
    final_psnr = None if mean_final_psnr_db is None else float(mean_final_psnr_db)
    refined_psnr = None if mean_refined_psnr_db is None else float(mean_refined_psnr_db)

    chosen_psnr = refined_psnr if refined_psnr is not None else final_psnr
    if chosen_psnr is None:
        return {"phase2_score": float("-inf"), "refined_loss_ratio": None, "phase2_flag": "missing_psnr"}
    if final_loss is None or refined_loss is None or final_loss <= 0.0:
        return {"phase2_score": chosen_psnr, "refined_loss_ratio": None, "phase2_flag": "psnr_only"}

    loss_ratio = refined_loss / final_loss
    penalty = max(0.0, loss_ratio - 1.0)
    score = chosen_psnr - 2.0 * penalty
    if refined_psnr is not None and final_psnr is not None and refined_psnr > final_psnr and loss_ratio > 1.5:
        flag = "psnr_up_loss_up"
    elif loss_ratio > 1.2:
        flag = "loss_regression"
    else:
        flag = "ok"
    return {
        "phase2_score": float(score),
        "refined_loss_ratio": float(loss_ratio),
        "phase2_flag": flag,
    }


def _save_sample_artifacts(run_dir: Path, sample_index: int, label_name: str, x_true, x_hat, state, cfg) -> dict[str, str | None]:
    sample_dir = run_dir / f"sample_{sample_index}_{_slugify(label_name)}"
    history_csv = write_history_csv(state.history, sample_dir / "history.csv")
    history_plot = save_history_plot(state.history, sample_dir / "history.png")
    recon_plot = save_reconstruction_plot(
        x_true=x_true,
        x_init=state.metadata["x_init"],
        x_hat=x_hat,
        image_size=cfg.image_size,
        path=sample_dir / "reconstruction.png",
        title=(
            f"{cfg.dataset_name} {cfg.split} idx={sample_index} | "
            f"init={cfg.init} | solver={cfg.solver} | prior={cfg.prior} | "
            f"likelihood={cfg.likelihood} | refiner={cfg.refiner}"
        ),
        init_psnr_db=float(state.history["psnr"][0]) if state.history.get("psnr") else None,
        final_psnr_db=float(state.history["psnr"][-1]) if state.history.get("psnr") else None,
        final_loss=float(state.history["loss"][-1]) if state.history.get("loss") else None,
        refined_psnr_db=float(state.metadata["refined_psnr"]) if "refined_psnr" in state.metadata else None,
        refined_loss=float(state.metadata["refined_loss"]) if "refined_loss" in state.metadata else None,
    )
    return {
        "history_csv": history_csv.as_posix(),
        "history_plot": history_plot.as_posix() if history_plot is not None else None,
        "reconstruction_plot": recon_plot.as_posix() if recon_plot is not None else None,
    }


def _run_single_benchmark(cfg, device, dtype, cdtype, sample_indices: list[int], save_run_artifacts: bool = False) -> dict[str, object]:
    rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    rng.manual_seed(int(cfg.seed))
    masks = gen_random_gaussian_masks(rng=rng, n=cfg.image_size, snapshots=cfg.num_masks, dtype=dtype, device=device)
    operator = CDPOperator(masks=masks, dtype=dtype, cdtype=cdtype, device=device, normalize=cfg.normalize_operator)
    experiment = CDPExperiment(cfg)
    run_dir = cfg.save_path / _benchmark_run_name(cfg)

    rows: list[dict[str, object]] = []
    for sample_index, x_true, label_name in iter_phase_samples(
        dataset_name=cfg.dataset_name,
        data_dir=cfg.data_dir,
        image_size=cfg.image_size,
        split=cfg.split,
        sample_indices=sample_indices,
        batch_size=cfg.batch_size,
        cdtype=cdtype,
    ):
        x_true = x_true.to(device=device, dtype=cdtype)
        y = operator.measure(x_true, snr_db=cfg.snr_db)
        x_hat, state = experiment.run(y, operator, x_true=x_true)

        row = {
            "sample_index": int(sample_index),
            "label_name": label_name,
            "init_psnr_db": float(state.history["psnr"][0]) if state.history.get("psnr") else None,
            "final_psnr_db": float(state.history["psnr"][-1]) if state.history.get("psnr") else None,
            "best_psnr_db": float(max(state.history["psnr"])) if state.history.get("psnr") else None,
            "final_loss": float(state.history["loss"][-1]) if state.history.get("loss") else None,
            "refined_psnr_db": float(state.metadata["refined_psnr"]) if "refined_psnr" in state.metadata else None,
            "refined_loss": float(state.metadata["refined_loss"]) if "refined_loss" in state.metadata else None,
            "history_length": len(state.history.get("iter", [])),
        }
        if row["init_psnr_db"] is not None and row["final_psnr_db"] is not None:
            row["final_psnr_gain_db"] = float(row["final_psnr_db"] - row["init_psnr_db"])
        else:
            row["final_psnr_gain_db"] = None
        if row["init_psnr_db"] is not None and row["refined_psnr_db"] is not None:
            row["refined_psnr_gain_db"] = float(row["refined_psnr_db"] - row["init_psnr_db"])
        else:
            row["refined_psnr_gain_db"] = None
        if save_run_artifacts:
            row["artifacts"] = _save_sample_artifacts(run_dir, int(sample_index), label_name, x_true, x_hat, state, cfg)
        rows.append(row)

    return {
        "config": experiment.summary()["config"],
        "device_resolved": str(device),
        "num_samples": len(rows),
        "sample_indices": sample_indices,
        "mean_init_psnr_db": mean(row["init_psnr_db"] for row in rows) if rows else None,
        "mean_final_psnr_db": mean(row["final_psnr_db"] for row in rows) if rows else None,
        "mean_best_psnr_db": mean(row["best_psnr_db"] for row in rows) if rows else None,
        "mean_final_psnr_gain_db": mean(row["final_psnr_gain_db"] for row in rows if row["final_psnr_gain_db"] is not None) if any(row["final_psnr_gain_db"] is not None for row in rows) else None,
        "mean_refined_psnr_gain_db": mean(row["refined_psnr_gain_db"] for row in rows if row["refined_psnr_gain_db"] is not None) if any(row["refined_psnr_gain_db"] is not None for row in rows) else None,
        "mean_final_loss": mean(row["final_loss"] for row in rows) if rows else None,
        "mean_refined_psnr_db": mean(row["refined_psnr_db"] for row in rows if row["refined_psnr_db"] is not None) if any(row["refined_psnr_db"] is not None for row in rows) else None,
        "mean_refined_loss": mean(row["refined_loss"] for row in rows if row["refined_loss"] is not None) if any(row["refined_loss"] is not None for row in rows) else None,
        "rows": rows,
    }


def _resolve_compare_axes(args, cfg):
    compare_inits = args.compare_inits or [cfg.init]
    compare_solvers = args.compare_solvers or [cfg.solver]
    compare_priors = args.compare_priors or [cfg.prior]
    compare_likelihoods = args.compare_likelihoods or [cfg.likelihood]
    compare_refiners = args.compare_refiners or [cfg.refiner]

    if args.suite_preset is not None:
        preset = SUITE_PRESETS[str(args.suite_preset)]
        compare_inits = preset.get("compare_inits", compare_inits)
        compare_solvers = preset.get("compare_solvers", compare_solvers)
        compare_priors = preset.get("compare_priors", compare_priors)
        compare_likelihoods = preset.get("compare_likelihoods", compare_likelihoods)
        compare_refiners = preset.get("compare_refiners", compare_refiners)

    return compare_inits, compare_solvers, compare_priors, compare_likelihoods, compare_refiners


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


def main() -> None:
    args = build_parser().parse_args()
    cfg = _build_config(args)
    cfg = _apply_suite_preset_overrides(args, cfg)
    device = torch.device("cuda" if cfg.device == "cuda" and torch.cuda.is_available() else "cpu")
    dtype, cdtype = get_dtypes(cfg.precision)
    sample_indices = list(SAMPLE_PRESETS[str(args.sample_preset)]) if args.sample_preset is not None else [int(idx) for idx in args.sample_indices]

    compare_inits, compare_solvers, compare_priors, compare_likelihoods, compare_refiners = _resolve_compare_axes(args, cfg)

    if len(compare_inits) == len(compare_solvers) == len(compare_priors) == len(compare_likelihoods) == len(compare_refiners) == 1:
        summary = _run_single_benchmark(cfg, device, dtype, cdtype, sample_indices, save_run_artifacts=args.save_run_artifacts)
        json_path = cfg.save_path / f"{args.summary_name}.json"
        csv_path = cfg.save_path / f"{args.summary_name}.csv"
        write_json(summary, json_path)
        _write_summary_csv(summary["rows"], csv_path)
        print(json.dumps(summary, indent=2))
        return

    suite_rows: list[dict[str, object]] = []
    suite_summaries: list[dict[str, object]] = []
    for init_name, solver_name, prior_name, likelihood_name, refiner_name in product(
        compare_inits, compare_solvers, compare_priors, compare_likelihoods, compare_refiners
    ):
        run_cfg = replace(
            cfg,
            init=str(init_name),
            solver=str(solver_name),
            prior=str(prior_name),
            likelihood=str(likelihood_name),
            refiner=str(refiner_name),
        )
        run_name = _benchmark_run_name(run_cfg)
        summary = _run_single_benchmark(run_cfg, device, dtype, cdtype, sample_indices, save_run_artifacts=args.save_run_artifacts)
        summary["run_name"] = run_name
        suite_summaries.append(summary)
        suite_rows.append(
            {
                "run_name": run_name,
                "init": run_cfg.init,
                "solver": run_cfg.solver,
                "prior": run_cfg.prior,
                "likelihood": run_cfg.likelihood,
                "refiner": run_cfg.refiner,
                "mean_init_psnr_db": summary["mean_init_psnr_db"],
                "mean_final_psnr_db": summary["mean_final_psnr_db"],
                "mean_best_psnr_db": summary["mean_best_psnr_db"],
                "mean_final_psnr_gain_db": summary["mean_final_psnr_gain_db"],
                "mean_refined_psnr_gain_db": summary["mean_refined_psnr_gain_db"],
                "mean_final_loss": summary["mean_final_loss"],
                "mean_refined_psnr_db": summary["mean_refined_psnr_db"],
                "mean_refined_loss": summary["mean_refined_loss"],
                "num_samples": summary["num_samples"],
                **_phase2_metrics(
                    summary["mean_final_loss"],
                    summary["mean_refined_loss"],
                    summary["mean_final_psnr_db"],
                    summary["mean_refined_psnr_db"],
                ),
            }
        )

    suite_rows.sort(
        key=lambda row: (
            float(row["phase2_score"]),
            -float(row["mean_refined_psnr_db"] if row["mean_refined_psnr_db"] is not None else row["mean_final_psnr_db"]),
        ),
        reverse=True,
    )
    suite_report = {
        "base_config": cfg.__dict__,
        "profile": args.profile,
        "suite_preset": args.suite_preset,
        "suite_preset_overrides": {
            key: value
            for key, value in (SUITE_PRESETS[str(args.suite_preset)].items() if args.suite_preset is not None else [])
            if not str(key).startswith("compare_")
        },
        "sample_preset": args.sample_preset,
        "device_resolved": str(device),
        "sample_indices": sample_indices,
        "compare_inits": compare_inits,
        "compare_solvers": compare_solvers,
        "compare_priors": compare_priors,
        "compare_likelihoods": compare_likelihoods,
        "compare_refiners": compare_refiners,
        "runs": suite_rows,
        "details": suite_summaries,
    }
    json_path = cfg.save_path / f"{args.summary_name}.json"
    csv_path = cfg.save_path / f"{args.summary_name}.csv"
    write_json(suite_report, json_path)
    _write_suite_csv(suite_rows, csv_path)
    print(json.dumps(suite_report, indent=2))


if __name__ == "__main__":
    main()
