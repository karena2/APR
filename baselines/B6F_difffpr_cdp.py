from __future__ import annotations

import argparse
import csv
import json
import sys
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
from blocks.reconstructors import RECONSTRUCTOR_REGISTRY
from blocks.reconstructors.difffpr_cdp.config import (
    SAMPLING_MODES,
    DiffFPRCDPConfig,
)
from utils.baseline_instrumentation import (
    BaselineRunTracker,
    INSTRUMENTATION_ROW_FIELDS,
    runtime_environment,
    successful_run_fields,
    summarize_instrumentation,
)
from utils.common import get_dtypes
from utils.io import write_json
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Full DiffFPR sampling loop adapted to the project's masked CDP "
            "forward/adjoint operator and unit-modulus phase objects."
        )
    )
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        choices=["train", "validation", "all"],
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="./runs/baselines/B6F_difffpr_cdp",
    )
    parser.add_argument("--checkpoint", type=str, default="pretrained_weights/ffhq_10m.pt")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default=1)
    parser.add_argument(
        "--mask-design",
        type=str,
        default="uniform_phase",
        choices=["gaussian", "uniform_phase", "binary_j"],
    )
    parser.add_argument("--max-samples", type=int, default=1)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--diffusion-steps", type=int, default=1000)
    parser.add_argument("--inner-raar-steps", type=int, default=1)
    parser.add_argument("--raar-beta", type=float, default=0.75)
    parser.add_argument(
        "--sampling-mode",
        type=str,
        default="paper_ddim",
        choices=list(SAMPLING_MODES),
    )
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--save-figures",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--save-reconstructions", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the protocol without loading data or checkpoint.",
    )
    return parser


def build_config(args: argparse.Namespace, device: torch.device) -> DiffFPRCDPConfig:
    checkpoint = Path(args.checkpoint).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = (ROOT_DIR / checkpoint).resolve()
    cfg = DiffFPRCDPConfig(
        checkpoint=str(checkpoint),
        image_size=int(args.image_size),
        diffusion_steps=int(args.diffusion_steps),
        inner_raar_steps=int(args.inner_raar_steps),
        raar_beta=float(args.raar_beta),
        sampling_mode=str(args.sampling_mode),
        device=str(device),
        eps=float(args.eps),
    )
    cfg.validate()
    return cfg


def diffusion_seed(base_seed: int, sample_index: int) -> int:
    """Stable seed independent of how the dataset is chunked across jobs."""

    return int(
        (
            1_000_003 * int(base_seed)
            + 10_000_019 * int(sample_index)
            + 97
        )
        % (2**63 - 1)
    )


def write_rows_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_index",
        "image_path",
        "measurement_seed",
        "diffusion_seed",
        "rel_error_phase_aligned",
        "phase_psnr_db",
        "amplitude_error",
        "measurement_residual",
        "runtime_sec",
        "iterations",
        "denoiser_evaluations",
        "inner_raar_steps",
        "sampling_mode",
        *INSTRUMENTATION_ROW_FIELDS,
        "figure_path",
    ]
    # INSTRUMENTATION_ROW_FIELDS also contains runtime/prior-related fields;
    # dict.fromkeys preserves order while removing duplicate column names.
    fieldnames = list(dict.fromkeys(fieldnames))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def write_progress_snapshot(
    rows: list[dict[str, object]],
    sample_logs: list[dict[str, object]],
    output_dir: Path,
    *,
    status: str,
) -> None:
    """Persist completed images so an interrupted long run remains usable."""

    write_rows_csv(rows, output_dir / "per_sample.partial.csv")
    write_json(
        {
            "status": status,
            "num_completed_images": len(rows),
            "completed_sample_indices": [
                int(row["sample_index"]) for row in rows
            ],
            "rows": rows,
            "logs": sample_logs,
        },
        output_dir / "progress.json",
    )


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    instrumentation = summarize_instrumentation(rows)
    valid = [row for row in rows if not str(row.get("failure_type", "")).strip()]
    summary: dict[str, object] = {"num_samples": len(rows)}
    for name in (
        "rel_error_phase_aligned",
        "phase_psnr_db",
        "amplitude_error",
        "measurement_residual",
        "runtime_sec",
        "denoiser_evaluations",
    ):
        values = [float(row[name]) for row in valid]
        if values:
            summary[f"{name}_mean"] = float(mean(values))
            summary[f"{name}_std"] = float(pstdev(values)) if len(values) > 1 else 0.0
    summary.update(instrumentation)
    return summary


def main() -> None:
    args = build_parser().parse_args()
    device = resolve_device(args.device)
    if args.device == "cuda" and device.type != "cuda":
        raise RuntimeError("CUDA was requested but is unavailable.")
    cfg = build_config(args, device)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "method": "DiffFPR-CDP adaptation",
                    "config": asdict(cfg),
                    "operator": {
                        "type": "masked_coded_diffraction",
                        "num_masks": int(args.num_masks),
                        "mask_design": args.mask_design,
                        "snr_db": args.snr_db,
                    },
                },
                indent=2,
            )
        )
        return

    dtype, cdtype = get_dtypes(args.precision)
    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = list_images(Path(args.data_dir).expanduser(), args.split)
    selected_paths = image_paths[
        args.start_index : args.start_index + args.max_samples
    ]
    if not selected_paths:
        raise ValueError("No samples selected.")

    operator, masks = make_operator(
        args.image_size,
        args.num_masks,
        args.seed,
        dtype,
        cdtype,
        device,
        args.mask_design,
    )
    reconstructor = RECONSTRUCTOR_REGISTRY.build("difffpr_cdp")
    # Loading/checkpoint hashing is one-time setup and is excluded from each
    # image's inference time, consistently with the learned baselines.
    reconstructor.prepare(cfg)

    rows: list[dict[str, object]] = []
    sample_logs: list[dict[str, object]] = []
    recon_dir = output_dir / "reconstructions"
    figure_dir = output_dir / "figures"
    if args.save_reconstructions:
        recon_dir.mkdir(parents=True, exist_ok=True)
    if args.save_figures:
        figure_dir.mkdir(parents=True, exist_ok=True)

    for sample_index, image_path in enumerate(
        selected_paths,
        start=args.start_index,
    ):
        x_true, gt_gray = load_phase_object(
            image_path,
            args.image_size,
            cdtype,
            device,
        )
        measurement_seed = int(args.seed + sample_index)
        y = observe_cdp(x_true, operator, args.snr_db, measurement_seed)
        run_seed = diffusion_seed(args.seed, sample_index)
        tracker = BaselineRunTracker(operator, device)
        tracker.start()
        logs: list[dict[str, object]] = []

        def progress(info: dict[str, object]) -> None:
            iteration = int(info["iteration"])
            should_log = (
                iteration == 1
                or iteration == int(info["total_iterations"])
                or (args.log_every > 0 and iteration % args.log_every == 0)
            )
            if not should_log:
                return
            trajectory = tracker.snapshot(prior_calls=iteration)
            with tracker.pause_diagnostics():
                x_current = torch.as_tensor(info["x"])
                log = {
                    "iteration": iteration,
                    "timestep": int(info["timestep"]),
                    "damping_weight": float(info["damping_weight"]),
                    "phase_psnr_db": compute_global_phase_psnr(x_current, x_true),
                    "measurement_residual": measurement_residual(
                        x_current,
                        y,
                        operator,
                        args.eps,
                    ),
                    **trajectory,
                }
                logs.append(log)
            print(
                f"[B6F] sample={sample_index:06d} "
                f"step={iteration:04d}/{int(info['total_iterations']):04d} "
                f"t={int(info['timestep']):03d} "
                f"PSNR={float(log['phase_psnr_db']):.2f}dB"
            )

        result = reconstructor.reconstruct(
            y,
            operator,
            cfg,
            seed=run_seed,
            callback=progress,
        )
        run_fields = successful_run_fields(
            tracker,
            prior_calls=int(result.metadata["denoiser_evaluations"]),
        )
        with tracker.pause_diagnostics():
            x_hat_aligned = align_to_ground_truth(result.x, x_true)
            row: dict[str, object] = {
                "sample_index": int(sample_index),
                "image_path": image_path.as_posix(),
                "measurement_seed": measurement_seed,
                "diffusion_seed": int(run_seed),
                "rel_error_phase_aligned": relative_error(
                    x_hat_aligned,
                    x_true,
                    args.eps,
                ),
                "phase_psnr_db": compute_global_phase_psnr(result.x, x_true),
                "amplitude_error": amplitude_error(result.x, x_true, args.eps),
                "measurement_residual": measurement_residual(
                    result.x,
                    y,
                    operator,
                    args.eps,
                ),
                **run_fields,
                "iterations": int(result.iterations),
                "denoiser_evaluations": int(
                    result.metadata["denoiser_evaluations"]
                ),
                "inner_raar_steps": int(result.metadata["inner_raar_steps"]),
                "sampling_mode": str(result.metadata["sampling_mode"]),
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
                    title_prefix="B6F DiffFPR-CDP adaptation",
                )
        rows.append(row)
        sample_logs.append(
            {
                "sample_index": int(sample_index),
                "image_path": image_path.as_posix(),
                "measurement_seed": measurement_seed,
                "diffusion_seed": int(run_seed),
                "logs": logs,
            }
        )
        if args.save_reconstructions:
            torch.save(
                {
                    "x_true": x_true.cpu(),
                    "x_hat": result.x.cpu(),
                    "y": y.cpu(),
                    "metrics": row,
                    "metadata": result.metadata,
                    "logs": logs,
                },
                recon_dir / f"sample_{sample_index:06d}.pt",
            )
        write_progress_snapshot(
            rows,
            sample_logs,
            output_dir,
            status="running",
        )

    model_metadata = dict(result.metadata)
    report = {
        "baseline_id": "B6F",
        "baseline_name": "difffpr_cdp_adaptation",
        "display_name": "DiffFPR-CDP adaptation",
        "pipeline": {
            "type": "end_to_end_reconstructor",
            "diffusion": "official DiffFPR FFHQ architecture and checkpoint",
            "measurement_guidance": (
                "RAAR with CDP amplitude replacement using CDPOperator A/A^H; "
                "exact for the default one-mask unitary operator and a "
                "tight-frame backprojection for multiple masks"
            ),
            "object_constraint": "unit_modulus_complex_phase",
            "restart_protocol": (
                "one deterministic trajectory per image and experiment seed; "
                "no ground-truth-based best-of-restarts selection"
            ),
            "scientific_scope": (
                "Full DiffFPR sampling structure adapted from oversampled RGB "
                "Fourier phase retrieval to masked CDP phase retrieval; not an "
                "exact reproduction of the original measurement model."
            ),
        },
        "config": asdict(cfg),
        "experiment": {
            "data_dir": args.data_dir,
            "split": args.split,
            "num_selected_images": len(selected_paths),
            "num_masks": int(args.num_masks),
            "mask_design": args.mask_design,
            "snr_db": args.snr_db,
            "measurement_seed": int(args.seed),
            "diffusion_restarts_per_image": 1,
            "oracle_restart_selection": False,
            "precision": int(args.precision),
        },
        "model_provenance": {
            key: model_metadata[key]
            for key in (
                "upstream_repository",
                "upstream_commit",
                "checkpoint_path",
                "checkpoint_sha256",
            )
        },
        "mask_shape": list(masks.shape),
        "summary": summarize(rows),
        "rows": rows,
        "logs": sample_logs,
        "environment": runtime_environment(device),
        "instrumentation": {
            "scope": "reconstruction_only_model_already_loaded",
            "operator_count_unit": "one batched A or A^H invocation",
            "prior_calls_meaning": "diffusion_denoiser_evaluations",
            "excluded": [
                "checkpoint_loading",
                "observation_synthesis",
                "metrics",
                "figures",
                "serialization",
            ],
        },
    }
    write_json(report, output_dir / "report.json")
    write_rows_csv(rows, output_dir / "per_sample.csv")
    torch.save(
        {"masks": masks.cpu(), "config": asdict(cfg)},
        output_dir / "operator_masks.pt",
    )
    write_progress_snapshot(rows, sample_logs, output_dir, status="complete")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
