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
from blocks.init import bregman_spectral as _bregman_spectral  # noqa: F401
from blocks.init import truncated_spectral as _truncated_spectral  # noqa: F401
from blocks.init.base import INITIALIZER_REGISTRY
from blocks.likelihoods import gaussian as _gaussian  # noqa: F401
from blocks.likelihoods.base import LIKELIHOOD_REGISTRY
from blocks.solvers import wirtinger_flow as _wirtinger_flow  # noqa: F401
from blocks.solvers.base import SOLVER_REGISTRY
from config.schema import CDPConfig
from utils.common import get_dtypes
from utils.io import write_json
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "B2 noisy-observation baseline for coded diffraction phase retrieval: "
            "configurable spectral initialization + truncated Wirtinger flow + intensity least-squares."
        )
    )
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "all"])
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/B2A_twf")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default=4)
    parser.add_argument("--mask-design", type=str, default="uniform_phase", choices=["gaussian", "uniform_phase", "binary_j"])
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--max-iters", type=int, default=0)
    parser.add_argument("--step-size", type=float, default=0.002)
    parser.add_argument("--amplitude-flow-gamma", type=float, default=0.01)
    parser.add_argument("--init", type=str, default="truncated_spectral", choices=["truncated_spectral", "bregman_spectral"])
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


def build_config(args: argparse.Namespace, device: torch.device) -> CDPConfig:
    return CDPConfig(
        init=args.init,
        solver="wirtinger_flow",
        likelihood="gaussian",
        prior="none",
        image_size=args.image_size,
        num_masks=args.num_masks,
        mask_type=args.mask_design,
        max_iters=args.max_iters,
        step_size=args.step_size,
        amplitude_flow_gamma=args.amplitude_flow_gamma,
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


def baseline_metadata(init_name: str) -> tuple[str, str, str, str, str]:
    if init_name == "bregman_spectral":
        return (
            "B2.B",
            "bregman_twf",
            "Bregman spectral initialization followed by truncated Wirtinger flow on noisy coded-diffraction intensity observations.",
            "bregman_spectral",
            "B2B Bregman init + TWF",
        )
    return (
        "B2.A",
        "twf",
        "Truncated spectral initialization followed by truncated Wirtinger flow on noisy coded-diffraction intensity observations.",
        "truncated_spectral",
        "B2A TWF",
    )


def write_rows_csv(rows: list[dict[str, object]], path: Path) -> None:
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


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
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


def main() -> None:
    args = build_parser().parse_args()
    device = resolve_device(args.device)
    dtype, cdtype = get_dtypes(args.precision)
    cfg = build_config(args, device)
    baseline_id, baseline_name, description, init_label, title_prefix = baseline_metadata(cfg.init)

    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list_images(Path(args.data_dir).expanduser(), args.split)
    selected_paths = image_paths[args.start_index : args.start_index + args.max_samples]
    if not selected_paths:
        raise ValueError("No samples selected.")

    operator, masks = make_operator(args.image_size, args.num_masks, args.seed, dtype, cdtype, device, args.mask_design)
    initializer = INITIALIZER_REGISTRY.build(cfg.init)
    solver = SOLVER_REGISTRY.build("wirtinger_flow")
    likelihood = LIKELIHOOD_REGISTRY.build("gaussian")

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
        best_x = state.x.detach().clone()
        best_loss = likelihood.loss(state.x, state.y, operator, cfg)
        logs = []
        for iteration in range(1, int(cfg.max_iters) + 1):
            state = solver.step(state, operator, likelihood, cfg)
            current_loss = likelihood.loss(state.x, state.y, operator, cfg)
            if torch.isfinite(current_loss) and current_loss <= best_loss:
                best_loss = current_loss
                best_x = state.x.detach().clone()
            if args.log_every > 0 and (iteration == 1 or iteration % args.log_every == 0 or iteration == int(cfg.max_iters)):
                logs.append(
                    {
                        "iteration": iteration,
                        "measurement_residual": measurement_residual(state.x, y, operator, args.eps),
                        "phase_psnr_db": compute_global_phase_psnr(state.x, x_true),
                    }
                )
        runtime_sec = time.perf_counter() - tic
        x_eval = best_x
        x_hat_aligned = align_to_ground_truth(x_eval, x_true)
        row = {
            "sample_index": int(sample_index),
            "image_path": image_path.as_posix(),
            "init_rel_error_phase_aligned": relative_error(x0, x_true, args.eps),
            "init_phase_psnr_db": compute_global_phase_psnr(x0, x_true),
            "init_measurement_residual": measurement_residual(x0, y, operator, args.eps),
            "rel_error_phase_aligned": relative_error(x_eval, x_true, args.eps),
            "phase_psnr_db": compute_global_phase_psnr(x_eval, x_true),
            "amplitude_error": amplitude_error(x_eval, x_true, args.eps),
            "measurement_residual": measurement_residual(x_eval, y, operator, args.eps),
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
                {"x_true": x_true.cpu(), "x0": x0.cpu(), "x_hat": x_eval.cpu(), "y": y.cpu(), "metrics": row, "logs": logs},
                recon_dir / f"sample_{sample_index:06d}.pt",
            )
        print(f"[B2] {sample_index:06d} RE={row['rel_error_phase_aligned']:.6f} PSNR={row['phase_psnr_db']:.2f}dB")

    report = {
        "baseline_id": baseline_id,
        "baseline_name": baseline_name,
        "description": description,
        "noise_model": f"snr_db={args.snr_db}",
        "pipeline": {
            "init": cfg.init,
            "solver": "wirtinger_flow",
            "likelihood": "gaussian",
            "paper_alignment": f"{init_label} init plus truncated intensity-residual Wirtinger flow, adapted to the shared noisy CDP benchmark.",
        },
        "config": asdict(cfg),
        "dataset": {"path": args.data_dir, "split": args.split, "num_selected_images": len(selected_paths)},
        "mask_shape": list(masks.shape),
        "summary": summarize(rows),
        "rows": rows,
        "logs": sample_logs,
    }
    write_json(report, output_dir / "report.json")
    write_rows_csv(rows, output_dir / "per_sample.csv")
    torch.save({"masks": masks.cpu(), "config": asdict(cfg)}, output_dir / "operator_masks.pt")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
