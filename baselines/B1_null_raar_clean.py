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

from baselines.B0_truncated_spectral_clean import (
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
from blocks.init.base import INITIALIZER_REGISTRY
from blocks.likelihoods import amplitude as _amplitude  # noqa: F401
from blocks.likelihoods.base import LIKELIHOOD_REGISTRY
from blocks.solvers import ap as _ap  # noqa: F401
from blocks.solvers import raar as _raar  # noqa: F401
from blocks.solvers.base import SOLVER_REGISTRY
from config.schema import CDPConfig
from utils.common import get_dtypes
from utils.io import write_json
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "B1 clean-observation baseline for coded diffraction phase retrieval: "
            "faces256/ffhq256 grayscale phase-only objects, null initialization, "
            "AP projection solver by default, amplitude projection, no measurement noise."
        )
    )
    parser.add_argument("--data-dir", type=str, default="/home/enmartz/Datasets/ffhq256")
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "all"])
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/B1_null_raar_clean")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--max-iters", type=int, default=500)
    parser.add_argument("--projection-solver", type=str, default="ap", choices=["ap", "raar"])
    parser.add_argument("--raar-beta", type=float, default=0.75)
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-null-frac", type=float, default=0.5)
    parser.add_argument("--init-project", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--save-figures", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-reconstructions", action="store_true")
    return parser


def build_config(args: argparse.Namespace, device: torch.device) -> CDPConfig:
    return CDPConfig(
        init="null_init",
        solver=args.projection_solver,
        likelihood="amplitude",
        prior="none",
        image_size=args.image_size,
        num_masks=args.num_masks,
        max_iters=args.max_iters,
        raar_beta=args.raar_beta,
        admm_rho=args.eps,
        init_power_iters=args.init_power_iters,
        init_null_frac=args.init_null_frac,
        init_project=args.init_project,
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


def collect_metrics(prefix: str, x: torch.Tensor, x_true: torch.Tensor, y: torch.Tensor, operator, eps: float) -> dict[str, float]:
    return {
        f"{prefix}_rel_error_phase_aligned": relative_error(x, x_true, eps),
        f"{prefix}_phase_psnr_db": compute_global_phase_psnr(x, x_true),
        f"{prefix}_amplitude_error": amplitude_error(x, x_true, eps),
        f"{prefix}_measurement_residual": measurement_residual(x, y, operator, eps),
    }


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
        summary[f"{name}_min"] = float(min(values))
        summary[f"{name}_max"] = float(max(values))
    return summary


def main() -> None:
    args = build_parser().parse_args()
    device = resolve_device(args.device)
    dtype, cdtype = get_dtypes(args.precision)
    cfg = build_config(args, device)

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
    )
    initializer = INITIALIZER_REGISTRY.build("null_init")
    solver = SOLVER_REGISTRY.build(args.projection_solver)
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
            **collect_metrics("init", x0, x_true, y, operator, args.eps),
            "rel_error_phase_aligned": relative_error(state.x, x_true, args.eps),
            "phase_psnr_db": compute_global_phase_psnr(state.x, x_true),
            "amplitude_error": amplitude_error(state.x, x_true, args.eps),
            "measurement_residual": measurement_residual(state.x, y, operator, args.eps),
            "runtime_sec": float(runtime_sec),
            "iterations": int(state.iteration),
            "figure_path": None,
        }

        x_hat_aligned = align_to_ground_truth(state.x, x_true)
        if args.save_figures:
            row["figure_path"] = save_sample_figure(
                x_true=x_true,
                observation=y,
                x_hat_aligned=x_hat_aligned,
                gt_gray=gt_gray,
                row=row,
                image_size=args.image_size,
                output_dir=figure_dir,
                title_prefix=f"B1 null init + {args.projection_solver.upper()} clean",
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
        "baseline_id": "B1",
        "baseline_name": "null_raar_clean",
        "description": "Null initialization followed by RAAR with clean amplitude projection.",
        "noise_model": "none",
        "operator": "coded_diffraction",
        "object_model": {
            "source": "faces256/ffhq256 image",
            "color_policy": "grayscale",
            "complex_object": "phase_only",
            "mapping": "x = exp(1j * (2*pi*I_gray - pi)), I_gray in [0, 1]",
        },
        "pipeline": {
            "init": "null_init",
            "solver": args.projection_solver,
            "likelihood": "amplitude",
            "prior": "none",
            "amplitude_projection_policy": f"snr_db={args.snr_db}, admm_rho=eps for near-exact noisy projection",
            "reference_measurement_count": "Chen-Fannjiang-Liu use one or two coded diffraction patterns in their setting. This benchmark defaults to eight masks because the shared phase-only CDP protocol without oversampling needs more masks for comparable convergence.",
            "paper_alignment": "projection_solver=ap and init_null_frac=0.5 are the paper-aligned mode; RAAR is kept only as a repo variant.",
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
        "summary": summarize(rows),
        "rows": rows,
        "logs": sample_logs,
    }

    write_json(report, output_dir / "report.json")
    write_rows_csv(rows, output_dir / "per_sample.csv")
    torch.save({"masks": masks.detach().cpu(), "config": asdict(cfg)}, output_dir / "operator_masks.pt")

    print(json.dumps(report["summary"], indent=2))
    print(f"Saved B1 outputs to: {output_dir.as_posix()}")


if __name__ == "__main__":
    main()
