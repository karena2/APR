"""Batched runner for the B6F DiffFPR-CDP adaptation (same method, several images per U-Net call).

Identical protocol to ``B6F_difffpr_cdp.py``: same arguments, masks, measurement seeds
(``seed + sample_index``) and per-image diffusion seeds. Every image of a batch gets its own
noise generator seeded exactly as in the one-image run, and DiffFPR has no coupling between
images, so a batch reproduces the one-image results up to floating-point differences of the
batched network evaluation. Only the speed changes.

Usage: the ``B6F_difffpr_cdp.py`` arguments plus ``--batch-size`` (default 16).
Timing fields: ``batch_runtime_sec`` is the time of the whole batch and ``runtime_sec`` is
that time divided by the batch size; operator counts are per batched A or A^H call.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines.B6F_difffpr_cdp import (  # noqa: E402
    build_config,
    build_parser,
    diffusion_seed,
    summarize,
    write_progress_snapshot,
    write_rows_csv,
)
from baselines.common import (  # noqa: E402
    amplitude_error,
    list_images,
    load_phase_batch,
    make_operator,
    measurement_residual,
    observe_cdp_batch,
    relative_error,
    resolve_device,
)
from blocks.reconstructors import RECONSTRUCTOR_REGISTRY  # noqa: E402
from utils.baseline_instrumentation import (  # noqa: E402
    BaselineRunTracker,
    runtime_environment,
    successful_run_fields,
)
from utils.common import get_dtypes  # noqa: E402
from utils.io import write_json  # noqa: E402
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr  # noqa: E402


def main() -> None:
    parser = build_parser()
    parser.add_argument("--batch-size", type=int, default=16, help="Images per diffusion batch.")
    args = parser.parse_args()
    device = resolve_device(args.device)
    if args.device == "cuda" and device.type != "cuda":
        raise RuntimeError("CUDA was requested but is unavailable.")
    cfg = build_config(args, device)
    dtype, cdtype = get_dtypes(args.precision)
    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = list_images(Path(args.data_dir).expanduser(), args.split)
    selected_paths = image_paths[args.start_index : args.start_index + args.max_samples]
    if not selected_paths:
        raise ValueError("No samples selected.")

    operator, masks = make_operator(args.image_size, args.num_masks, args.seed, dtype, cdtype, device, args.mask_design)
    reconstructor = RECONSTRUCTOR_REGISTRY.build("difffpr_cdp")
    reconstructor.prepare(cfg)

    rows: list[dict[str, object]] = []
    sample_logs: list[dict[str, object]] = []
    result = None
    for offset in range(0, len(selected_paths), args.batch_size):
        paths = selected_paths[offset : offset + args.batch_size]
        first_index = args.start_index + offset
        indices = list(range(first_index, first_index + len(paths)))
        x_true, _ = load_phase_batch(paths, args.image_size, cdtype, device)
        y = observe_cdp_batch(x_true, operator, args.snr_db, args.seed + first_index)
        seeds = [diffusion_seed(args.seed, index) for index in indices]

        tracker = BaselineRunTracker(operator, device)
        tracker.start()
        result = reconstructor.reconstruct(y, operator, cfg, seed=seeds)
        run_fields = successful_run_fields(tracker, prior_calls=int(result.metadata["denoiser_evaluations"]))
        batch_runtime = float(run_fields["runtime_sec"])
        with tracker.pause_diagnostics():
            for i, (index, path) in enumerate(zip(indices, paths)):
                x_i, xt_i, y_i = result.x[i : i + 1], x_true[i : i + 1], y[i : i + 1]
                row: dict[str, object] = {
                    "sample_index": int(index),
                    "image_path": path.as_posix(),
                    "measurement_seed": int(args.seed + index),
                    "diffusion_seed": int(seeds[i]),
                    "rel_error_phase_aligned": relative_error(align_to_ground_truth(x_i, xt_i), xt_i, args.eps),
                    "phase_psnr_db": compute_global_phase_psnr(x_i, xt_i),
                    "amplitude_error": amplitude_error(x_i, xt_i, args.eps),
                    "measurement_residual": measurement_residual(x_i, y_i, operator, args.eps),
                    **run_fields,
                    "runtime_sec": batch_runtime / len(paths),
                    "batch_runtime_sec": batch_runtime,
                    "instrumentation_batch_size": len(paths),
                    "iterations": int(result.iterations),
                    "denoiser_evaluations": int(result.metadata["denoiser_evaluations"]),
                    "inner_raar_steps": int(result.metadata["inner_raar_steps"]),
                    "sampling_mode": str(result.metadata["sampling_mode"]),
                    "figure_path": None,
                }
                rows.append(row)
                sample_logs.append({"sample_index": int(index), "image_path": path.as_posix(), "logs": []})
        print(f"[B6F-batched] images {indices[0]}-{indices[-1]}: "
              f"mean PSNR {sum(float(r['phase_psnr_db']) for r in rows[-len(paths):]) / len(paths):.2f} dB, "
              f"{batch_runtime:.1f} s ({batch_runtime / len(paths):.2f} s/image)", flush=True)
        write_progress_snapshot(rows, sample_logs, output_dir, status="running")

    report = {
        "baseline_id": "B6F",
        "baseline_name": "difffpr_cdp_adaptation",
        "display_name": "DiffFPR-CDP adaptation",
        "runner": "B6F_difffpr_cdp_batched.py",
        "batch_size": int(args.batch_size),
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
            key: result.metadata[key]
            for key in ("upstream_repository", "upstream_commit", "checkpoint_path", "checkpoint_sha256")
        },
        "mask_shape": list(masks.shape),
        "summary": summarize(rows),
        "rows": rows,
        "logs": sample_logs,
        "environment": runtime_environment(device),
    }
    write_json(report, output_dir / "report.json")
    write_rows_csv(rows, output_dir / "per_sample.csv")
    torch.save({"masks": masks.cpu(), "config": asdict(cfg)}, output_dir / "operator_masks.pt")
    write_progress_snapshot(rows, sample_logs, output_dir, status="complete")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
