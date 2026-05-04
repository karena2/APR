from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines.common import (
    amplitude_error,
    list_images,
    load_phase_object,
    make_operator,
    measurement_residual,
    observe_cdp,
    relative_error,
    resolve_device,
    save_sample_figure,
)
from blocks.init import null as _null  # noqa: F401
from blocks.init import bregman_spectral as _bregman_spectral  # noqa: F401
from blocks.init import truncated_spectral as _truncated_spectral  # noqa: F401
from blocks.init.base import INITIALIZER_REGISTRY
from blocks.likelihoods import amplitude as _amplitude  # noqa: F401
from blocks.likelihoods.base import LIKELIHOOD_REGISTRY
from blocks.solvers import ap as _ap  # noqa: F401
from blocks.solvers import amplitude_flow as _amplitude_flow  # noqa: F401
from blocks.solvers.base import SOLVER_REGISTRY
from config.schema import CDPConfig
from utils.common import get_dtypes
from utils.io import write_json
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr


def build_b1_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "B1-observation baseline for coded diffraction phase retrieval: "
            "faces256/ffhq256 grayscale phase-only objects, null initialization, "
            "paper-aligned parallel AP projection solver, amplitude projection, 30 dB measurement noise."
        )
    )
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "all"])
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/B1A_null_ap")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default=4)
    parser.add_argument("--mask-design", type=str, default="uniform_phase", choices=["gaussian", "uniform_phase", "binary_j"])
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--max-iters", type=int, default=1000)
    parser.add_argument("--init", type=str, default="null_init", choices=["null_init", "truncated_spectral", "bregman_spectral"])
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-null-frac", type=float, default=0.75)
    parser.add_argument("--init-project", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init-bregman-divergence", type=str, default="l2", choices=["kl", "poisson", "itakura_saito", "l2"])
    parser.add_argument("--init-bregman-tail", type=str, default="upper", choices=["upper", "lower", "two_sided"])
    parser.add_argument("--init-bregman-keep-frac", type=float, default=0.5)
    parser.add_argument("--init-bregman-clip-quantile", type=float, default=1.0)
    parser.add_argument("--init-truncated-spectral-alpha", type=float, default=1.0)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=5)
    parser.add_argument("--init-truncated-sigma", type=float, default=1.25)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--save-figures", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-reconstructions", action="store_true")
    return parser


def build_b1_config(args: argparse.Namespace, device: torch.device) -> CDPConfig:
    return CDPConfig(
        init=args.init,
        solver="pap",
        likelihood="amplitude",
        prior="none",
        image_size=args.image_size,
        num_masks=args.num_masks,
        mask_type=args.mask_design,
        max_iters=args.max_iters,
        admm_rho=0.0,
        init_power_iters=args.init_power_iters,
        init_null_frac=args.init_null_frac,
        init_project=args.init_project,
        init_bregman_divergence=args.init_bregman_divergence,
        init_bregman_tail=args.init_bregman_tail,
        init_bregman_keep_frac=args.init_bregman_keep_frac,
        init_bregman_clip_quantile=args.init_bregman_clip_quantile,
        init_truncated_spectral_alpha=args.init_truncated_spectral_alpha,
        init_truncated_kernel_size=args.init_truncated_kernel_size,
        init_truncated_sigma=args.init_truncated_sigma,
        eps=args.eps,
        snr_db=args.snr_db,
        seed=args.seed,
        precision=args.precision,
        device=str(device),
        dataset_name="faces256",
        split=args.split,
        batch_size=1,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
    )


def collect_b1_metrics(prefix: str, x: torch.Tensor, x_true: torch.Tensor, y: torch.Tensor, operator, eps: float) -> dict[str, float]:
    return {
        f"{prefix}_rel_error_phase_aligned": relative_error(x, x_true, eps),
        f"{prefix}_phase_psnr_db": compute_global_phase_psnr(x, x_true),
        f"{prefix}_amplitude_error": amplitude_error(x, x_true, eps),
        f"{prefix}_measurement_residual": measurement_residual(x, y, operator, eps),
    }


def write_b1_rows_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_index",
        "image_path",
        "init_rel_error_phase_aligned",
        "init_phase_psnr_db",
        "init_measurement_residual",
        "rel_error_phase_aligned",
        "phase_psnr_db",
        "amplitude_error",
        "measurement_residual",
        "runtime_sec",
        "iterations",
        "figure_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def summarize_b1_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    metric_names = [
        "init_rel_error_phase_aligned",
        "init_phase_psnr_db",
        "init_measurement_residual",
        "rel_error_phase_aligned",
        "phase_psnr_db",
        "amplitude_error",
        "measurement_residual",
        "runtime_sec",
    ]
    summary: dict[str, object] = {"num_samples": len(rows)}
    for name in metric_names:
        values = [float(row[name]) for row in rows]
        summary[f"{name}_mean"] = float(mean(values))
        summary[f"{name}_std"] = float(pstdev(values)) if len(values) > 1 else 0.0
        summary[f"{name}_min"] = float(min(values))
        summary[f"{name}_max"] = float(max(values))
    return summary


def b1_baseline_metadata(init_name: str) -> tuple[str, str, str, str]:
    if init_name == "bregman_spectral":
        return (
            "B1.B",
            "bregman_ap",
            "Bregman spectral initialization followed by paper-aligned parallel AP.",
            "B1 Bregman init + PAP",
        )
    if init_name == "truncated_spectral":
        return (
            "B1.S",
            "spectral_ap",
            "Truncated spectral initialization followed by paper-aligned parallel AP.",
            "B1 spectral init + PAP",
        )
    return (
        "B1.A",
        "null_ap",
        "Null initialization followed by paper-aligned parallel AP.",
        "B1 null init + PAP",
    )


def main_b1_ap() -> None:
    args = build_b1_parser().parse_args()
    device = resolve_device(args.device)
    dtype, cdtype = get_dtypes(args.precision)
    cfg = build_b1_config(args, device)
    baseline_id, baseline_name, description, title_prefix = b1_baseline_metadata(cfg.init)

    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list_images(Path(args.data_dir).expanduser(), args.split)
    selected_paths = image_paths[args.start_index : args.start_index + args.max_samples]
    if not selected_paths:
        raise ValueError(
            f"No samples selected. start-index={args.start_index}, "
            f"max-samples={args.max_samples}, dataset-size={len(image_paths)}."
        )

    operator, masks = make_operator(
        image_size=args.image_size,
        num_masks=args.num_masks,
        seed=args.seed,
        dtype=dtype,
        cdtype=cdtype,
        device=device,
        mask_design=args.mask_design,
    )
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    solver = SOLVER_REGISTRY.build("pap")
    likelihood = LIKELIHOOD_REGISTRY.build("amplitude")

    rows: list[dict[str, object]] = []
    sample_logs: list[dict[str, object]] = []
    recon_dir = output_dir / "reconstructions"
    figure_dir = output_dir / "figures"
    if args.save_reconstructions:
        recon_dir.mkdir(parents=True, exist_ok=True)
    if args.save_figures:
        figure_dir.mkdir(parents=True, exist_ok=True)

    for sample_index, image_path in enumerate(selected_paths, start=args.start_index):
        x_true, gt_gray = load_phase_object(image_path, args.image_size, cdtype, device)
        y = observe_cdp(x_true, operator, args.snr_db, args.seed + sample_index)

        if device.type == "cuda":
            torch.cuda.synchronize()
        tic = time.perf_counter()
        x0 = initializer.build(y, operator, cfg)
        state = solver.initialize(x0, y, operator, likelihood, prior=None, cfg=cfg)

        logs = []
        for iteration in range(1, int(cfg.max_iters) + 1):
            state = solver.step(state, operator, likelihood, cfg)
            if args.log_every > 0 and (iteration == 1 or iteration % args.log_every == 0 or iteration == int(cfg.max_iters)):
                logs.append(
                    {
                        "iteration": iteration,
                        "measurement_residual": measurement_residual(state.x, y, operator, args.eps),
                        "phase_psnr_db": compute_global_phase_psnr(state.x, x_true),
                    }
                )

        if device.type == "cuda":
            torch.cuda.synchronize()
        runtime_sec = time.perf_counter() - tic

        row = {
            "sample_index": int(sample_index),
            "image_path": image_path.as_posix(),
            **collect_b1_metrics("init", x0, x_true, y, operator, args.eps),
            "rel_error_phase_aligned": relative_error(state.x, x_true, args.eps),
            "phase_psnr_db": compute_global_phase_psnr(state.x, x_true),
            "amplitude_error": amplitude_error(state.x, x_true, args.eps),
            "measurement_residual": measurement_residual(state.x, y, operator, args.eps),
            "runtime_sec": float(runtime_sec),
            "iterations": int(state.iteration),
            "figure_path": None,
        }

        x_hat_aligned = align_to_ground_truth(state.x, x_true)
        x0_aligned = align_to_ground_truth(x0, x_true)
        if args.save_figures:
            row["figure_path"] = save_sample_figure(
                x_true=x_true,
                observation=y,
                x_init_aligned=x0_aligned,
                x_hat_aligned=x_hat_aligned,
                gt_gray=gt_gray,
                row=row,
                image_size=args.image_size,
                output_dir=figure_dir,
                title_prefix=title_prefix,
            )
        rows.append(row)
        sample_logs.append({"sample_index": int(sample_index), "image_path": image_path.as_posix(), "logs": logs})

        if args.save_reconstructions:
            torch.save(
                {
                    "x_true": x_true.detach().cpu(),
                    "gt_gray": gt_gray.detach().cpu(),
                    "x0": x0.detach().cpu(),
                    "x_hat": state.x.detach().cpu(),
                    "x_hat_aligned": x_hat_aligned.detach().cpu(),
                    "y": y.detach().cpu(),
                    "image_path": image_path.as_posix(),
                    "metrics": row,
                    "logs": logs,
                },
                recon_dir / f"sample_{sample_index:06d}.pt",
            )

        print(
            f"[B1] {sample_index:06d} "
            f"init_RE={row['init_rel_error_phase_aligned']:.6f} "
            f"RE={row['rel_error_phase_aligned']:.6f} "
            f"PSNR={row['phase_psnr_db']:.2f}dB "
            f"RRy={row['measurement_residual']:.6f} "
            f"t={runtime_sec:.3f}s"
        )

    report = {
        "baseline_id": baseline_id,
        "baseline_name": baseline_name,
        "description": description,
        "noise_model": "none" if args.snr_db <= 0 else f"gaussian_like_measurement_noise_at_snr_db={args.snr_db}",
        "operator": "coded_diffraction",
        "object_model": {
            "source": "faces256/ffhq256 image",
            "color_policy": "grayscale",
            "complex_object": "phase_only",
            "mapping": "x = exp(1j * (2*pi*I_gray - pi)), I_gray in [0, 1]",
        },
        "pipeline": {
            "init": cfg.init,
            "solver": "pap",
            "likelihood": "exact_amplitude_projection",
            "prior": "none",
            "amplitude_projection_policy": "PAP map: x <- A(sqrt(y) * A*x / |A*x|)",
            "reference_measurement_count": "Chen-Fannjiang-Liu use one or two coded diffraction patterns; this benchmark default uses num_masks=4.",
            "paper_alignment": "solver=pap follows the paper's X=C^n PAP mode; init_null_frac, init_project, num_masks, and snr_db are set by the shared benchmark/tuning.",
            "code_availability": "No official method repository was found during the baseline check.",
        },
        "config": asdict(cfg),
        "dataset": {
            "path": args.data_dir,
            "split": args.split,
            "num_available_images": len(image_paths),
            "start_index": args.start_index,
            "num_selected_images": len(selected_paths),
        },
        "mask_shape": list(masks.shape),
        "summary": summarize_b1_rows(rows),
        "rows": rows,
        "logs": sample_logs,
    }

    write_json(report, output_dir / "report.json")
    write_b1_rows_csv(rows, output_dir / "per_sample.csv")
    torch.save({"masks": masks.detach().cpu(), "config": asdict(cfg)}, output_dir / "operator_masks.pt")

    print(json.dumps(report["summary"], indent=2))
    print(f"Saved B1 outputs to: {output_dir.as_posix()}")


def build_b3_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "B3-observation baseline for coded diffraction phase retrieval: "
            "Bregman spectral initialization + reweighted amplitude flow + amplitude least-squares."
        )
    )
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "all"])
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/B3A_spectral_raf")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default=4)
    parser.add_argument("--mask-design", type=str, default="uniform_phase", choices=["gaussian", "uniform_phase", "binary_j"])
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--max-iters", type=int, default=250)
    parser.add_argument("--step-size", type=float, default=0.25)
    parser.add_argument("--init", type=str, default="bregman_spectral", choices=["bregman_spectral", "truncated_spectral"])
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-project", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init-bregman-divergence", type=str, default="l2", choices=["kl", "poisson", "itakura_saito", "l2"])
    parser.add_argument("--init-bregman-tail", type=str, default="upper", choices=["upper", "lower", "two_sided"])
    parser.add_argument("--init-bregman-keep-frac", type=float, default=0.5)
    parser.add_argument("--init-bregman-clip-quantile", type=float, default=1.0)
    parser.add_argument("--init-truncated-spectral-alpha", type=float, default=1.0)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=5)
    parser.add_argument("--init-truncated-sigma", type=float, default=1.25)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--save-figures", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-reconstructions", action="store_true")
    return parser


def build_b3_config(args: argparse.Namespace, device: torch.device) -> CDPConfig:
    return CDPConfig(
        init=args.init,
        solver="amplitude_flow",
        likelihood="amplitude",
        prior="none",
        image_size=args.image_size,
        num_masks=args.num_masks,
        mask_type=args.mask_design,
        max_iters=args.max_iters,
        step_size=args.step_size,
        init_power_iters=args.init_power_iters,
        init_project=args.init_project,
        init_bregman_divergence=args.init_bregman_divergence,
        init_bregman_tail=args.init_bregman_tail,
        init_bregman_keep_frac=args.init_bregman_keep_frac,
        init_bregman_clip_quantile=args.init_bregman_clip_quantile,
        init_truncated_spectral_alpha=args.init_truncated_spectral_alpha,
        init_truncated_kernel_size=args.init_truncated_kernel_size,
        init_truncated_sigma=args.init_truncated_sigma,
        eps=args.eps,
        snr_db=args.snr_db,
        seed=args.seed,
        precision=args.precision,
        device=str(device),
        dataset_name="faces256",
        split=args.split,
        batch_size=1,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
    )


def write_b3_rows_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_index",
        "image_path",
        "init_rel_error_phase_aligned",
        "init_phase_psnr_db",
        "init_measurement_residual",
        "rel_error_phase_aligned",
        "phase_psnr_db",
        "amplitude_error",
        "measurement_residual",
        "runtime_sec",
        "iterations",
        "figure_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def summarize_b3_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    metric_names = [
        "init_rel_error_phase_aligned",
        "init_phase_psnr_db",
        "init_measurement_residual",
        "rel_error_phase_aligned",
        "phase_psnr_db",
        "amplitude_error",
        "measurement_residual",
        "runtime_sec",
    ]
    summary: dict[str, object] = {"num_samples": len(rows)}
    for name in metric_names:
        values = [float(row[name]) for row in rows]
        summary[f"{name}_mean"] = float(mean(values))
        summary[f"{name}_std"] = float(pstdev(values)) if len(values) > 1 else 0.0
    return summary


def b3_baseline_metadata(init_name: str) -> tuple[str, str, str, str]:
    if init_name == "truncated_spectral":
        return (
            "B3.A",
            "spectral_raf",
            "Truncated spectral initialization followed by reweighted amplitude flow on noisy coded-diffraction observations.",
            "B3A spectral init + RAF",
        )
    return (
        "B3.B",
        "bregman_raf",
        "Bregman spectral initialization followed by reweighted amplitude flow on noisy coded-diffraction observations.",
        "B3B Bregman init + RAF",
    )


def main_b3_raf() -> None:
    args = build_b3_parser().parse_args()
    device = resolve_device(args.device)
    dtype, cdtype = get_dtypes(args.precision)
    cfg = build_b3_config(args, device)
    baseline_id, baseline_name, description, title_prefix = b3_baseline_metadata(cfg.init)

    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list_images(Path(args.data_dir).expanduser(), args.split)
    selected_paths = image_paths[args.start_index : args.start_index + args.max_samples]
    if not selected_paths:
        raise ValueError("No samples selected.")

    operator, masks = make_operator(args.image_size, args.num_masks, args.seed, dtype, cdtype, device, args.mask_design)
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    solver = SOLVER_REGISTRY.build("amplitude_flow")
    likelihood = LIKELIHOOD_REGISTRY.build("amplitude")

    rows: list[dict[str, object]] = []
    sample_logs: list[dict[str, object]] = []
    recon_dir = output_dir / "reconstructions"
    figure_dir = output_dir / "figures"
    if args.save_reconstructions:
        recon_dir.mkdir(parents=True, exist_ok=True)
    if args.save_figures:
        figure_dir.mkdir(parents=True, exist_ok=True)

    for sample_index, image_path in enumerate(selected_paths, start=args.start_index):
        x_true, gt_gray = load_phase_object(image_path, args.image_size, cdtype, device)
        y = observe_cdp(x_true, operator, args.snr_db, args.seed + sample_index)
        tic = time.perf_counter()
        x0 = initializer.build(y, operator, cfg)
        state = solver.initialize(x0, y, operator, likelihood, prior=None, cfg=cfg)
        logs = []
        for iteration in range(1, int(cfg.max_iters) + 1):
            state = solver.step(state, operator, likelihood, cfg)
            if args.log_every > 0 and (iteration == 1 or iteration % args.log_every == 0 or iteration == int(cfg.max_iters)):
                logs.append(
                    {
                        "iteration": iteration,
                        "measurement_residual": measurement_residual(state.x, y, operator, args.eps),
                        "phase_psnr_db": compute_global_phase_psnr(state.x, x_true),
                    }
                )
        runtime_sec = time.perf_counter() - tic
        x_hat_aligned = align_to_ground_truth(state.x, x_true)
        row = {
            "sample_index": int(sample_index),
            "image_path": image_path.as_posix(),
            "init_rel_error_phase_aligned": relative_error(x0, x_true, args.eps),
            "init_phase_psnr_db": compute_global_phase_psnr(x0, x_true),
            "init_measurement_residual": measurement_residual(x0, y, operator, args.eps),
            "rel_error_phase_aligned": relative_error(state.x, x_true, args.eps),
            "phase_psnr_db": compute_global_phase_psnr(state.x, x_true),
            "amplitude_error": amplitude_error(state.x, x_true, args.eps),
            "measurement_residual": measurement_residual(state.x, y, operator, args.eps),
            "runtime_sec": float(runtime_sec),
            "iterations": int(state.iteration),
            "figure_path": None,
        }
        if args.save_figures:
            row["figure_path"] = save_sample_figure(
                x_true=x_true,
                observation=y,
                x_hat_aligned=x_hat_aligned,
                gt_gray=gt_gray,
                row=row,
                image_size=args.image_size,
                output_dir=figure_dir,
                title_prefix=title_prefix,
            )
        rows.append(row)
        sample_logs.append({"sample_index": int(sample_index), "image_path": image_path.as_posix(), "logs": logs})
        if args.save_reconstructions:
            torch.save(
                {"x_true": x_true.cpu(), "x0": x0.cpu(), "x_hat": state.x.cpu(), "y": y.cpu(), "metrics": row, "logs": logs},
                recon_dir / f"sample_{sample_index:06d}.pt",
            )
        print(f"[B3] {sample_index:06d} RE={row['rel_error_phase_aligned']:.6f} PSNR={row['phase_psnr_db']:.2f}dB")

    report = {
        "baseline_id": baseline_id,
        "baseline_name": baseline_name,
        "description": description,
        "noise_model": f"snr_db={args.snr_db}",
        "pipeline": {
            "init": cfg.init,
            "solver": "amplitude_flow",
            "likelihood": "amplitude",
            "paper_alignment": "This is the closest block-level implementation of the weighted maximal-correlation spectral + RAF baseline available in the repo.",
        },
        "config": asdict(cfg),
        "dataset": {"path": args.data_dir, "split": args.split, "num_selected_images": len(selected_paths)},
        "mask_shape": list(masks.shape),
        "summary": summarize_b3_rows(rows),
        "rows": rows,
        "logs": sample_logs,
    }
    write_json(report, output_dir / "report.json")
    write_b3_rows_csv(rows, output_dir / "per_sample.csv")
    torch.save({"masks": masks.cpu(), "config": asdict(cfg)}, output_dir / "operator_masks.pt")
    print(json.dumps(report["summary"], indent=2))

