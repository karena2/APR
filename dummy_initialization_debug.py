from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from main_review import ReviewCodedDiffractionPhysics, _build_initial_guess, _loss_from_obs
from utils import gen_random_gaussian_masks, get_dataset, get_dtypes, global_phase_psnr


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Very simple dummy script to inspect only initialization with one STL10 example.")
    parser.add_argument("--n", type=int, default=96)
    parser.add_argument("--snap-y1", type=int, default=6)
    parser.add_argument("--x-init", type=str, default="truncated_spectral", choices=["ones", "random_unit", "spectral", "truncated_spectral", "alternating_projection", "taf_warm", "taf_ones_warm", "truncated_spectral_taf_warm"])
    parser.add_argument("--project-init", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-truncated-p", type=float, default=3.0)
    parser.add_argument("--init-truncated-p-grid", nargs="+", type=float, default=None)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=3)
    parser.add_argument("--init-truncated-kernel-grid", nargs="+", type=int, default=None)
    parser.add_argument("--init-truncated-sigma", type=float, default=1.0)
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--results-dir", type=str, default="./results/initialization_debug")
    return parser


@torch.no_grad()
def _load_stl10_example(data_dir: str, n: int, sample_index: int, cdtype) -> tuple[torch.Tensor, str]:
    _, _, _, class_names, _, _, testloader, _, _ = get_dataset(dataset="STL10", data_path=data_dir, batch_size=32, im_size=(n, n), validation_size=0.1, complexify=True, force_gray=True, phase_mode="signed_pi")

    seen = 0
    for images, labels in testloader:
        batch_size = images.shape[0]
        if seen + batch_size <= sample_index:
            seen += batch_size
            continue

        local_index = sample_index - seen
        x = images[local_index].to(dtype=cdtype)
        if x.ndim == 3 and x.shape[0] == 1:
            x = x[0]
        elif x.ndim == 3:
            x = x.mean(dim=0)
        label_name = class_names[int(labels[local_index])]
        return x.reshape(1, n * n), label_name

    raise ValueError(f"sample_index={sample_index} is out of range for the STL10 test split.")


def _default_init_cfg() -> dict[str, float]:
    return {
        "eps": 1e-8,
        "init_truncated_p": 3.0,
        "init_truncated_kernel_size": 3.0,
        "init_truncated_sigma": 1.0,
        "taf_alpha": 0.2,
        "twf_alpha_h": 5.0,
        "twf_z_lb": 0.3,
        "twf_z_ub": 5.0,
        "median_twf_alpha": 3.0,
        "raf_beta": 0.5,
        "raf_use_mask": 0.0,
        "rwf_eps": 1e-3,
        "itwf_alpha": 5.0,
        "itwf_keep_prob": 0.2,
        "prime_beta": 0.5,
        "prime_eps": 1e-3,
    }


def _display_image(x: torch.Tensor, n: int) -> torch.Tensor:
    phase = torch.angle(x.reshape(n, n)).detach().cpu()
    return ((phase + math.pi) / (2.0 * math.pi)).clamp(0.0, 1.0)


def _flatten_axes(axes):
    if isinstance(axes, plt.Axes):
        return [axes]
    return list(axes.flat)


def _normalize_kernel_size(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 == 1 else value + 1


def _prepare_grid(values, cast_fn):
    grid = []
    seen = set()
    for value in values:
        cast_value = cast_fn(value)
        key = f"{cast_value}"
        if key in seen:
            continue
        seen.add(key)
        grid.append(cast_value)
    return grid


def _plot_measurements(y: torch.Tensor):
    snapshots = y.shape[1]
    cols = min(4, snapshots)
    rows = math.ceil(snapshots / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.5 * rows))
    axes_flat = _flatten_axes(axes)
    y_cpu = y[0].detach().cpu()
    vmin = float(y_cpu.amin())
    vmax = float(y_cpu.amax())
    last_im = None

    for idx in range(snapshots):
        last_im = axes_flat[idx].imshow(y_cpu[idx], cmap="magma", vmin=vmin, vmax=vmax, interpolation="nearest")
        axes_flat[idx].set_title(f"Snapshot {idx + 1}")
        axes_flat[idx].axis("off")

    for idx in range(snapshots, len(axes_flat)):
        axes_flat[idx].axis("off")

    if last_im is not None:
        fig.colorbar(last_im, ax=axes_flat[:snapshots], shrink=0.8, pad=0.02)
    fig.suptitle("Measured Intensity Snapshots", fontsize=13)
    fig.tight_layout()


def _plot_gt_and_recons(x_true: torch.Tensor, rows: list[dict[str, object]], label_name: str, best_search_row: dict[str, float] | None):
    n = int(math.sqrt(x_true.shape[-1]))
    panel_count = len(rows) + 1
    cols = min(4, panel_count)
    grid_rows = math.ceil(panel_count / cols)

    fig, axes = plt.subplots(grid_rows, cols, figsize=(4.0 * cols, 4.0 * grid_rows))
    axes_flat = _flatten_axes(axes)

    axes_flat[0].imshow(_display_image(x_true, n), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes_flat[0].set_title(f"STL10: {label_name}")
    axes_flat[0].axis("off")

    for idx, row in enumerate(rows, start=1):
        axes_flat[idx].imshow(_display_image(row["x_init_aligned"], n), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        axes_flat[idx].set_title(
            f"{int(row['snapshots'])} snaps\nPSNR={float(row['init_psnr_db']):.2f} dB"
        )
        axes_flat[idx].axis("off")

    for idx in range(panel_count, len(axes_flat)):
        axes_flat[idx].axis("off")

    title = "STL10 Example And Initialization Reconstructions"
    if best_search_row is not None:
        title = (
            f"STL10 Example And Initialization Reconstructions\n"
            f"Best truncated-spectral config: p={float(best_search_row['p']):g}, "
            f"kernel={int(best_search_row['kernel_size'])}, sigma={float(best_search_row['sigma']):g}"
        )
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()


def _plot_metrics(rows: list[dict[str, object]]):
    snapshots = [int(row["snapshots"]) for row in rows]
    psnr_db = [float(row["init_psnr_db"]) for row in rows]
    losses = [max(float(row["init_loss"]), 1e-12) for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(snapshots, psnr_db, marker="o", linewidth=1.8)
    axes[0].set_xlabel("Number of snapshots")
    axes[0].set_ylabel("Init PSNR (dB)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(snapshots, losses, marker="o", linewidth=1.8)
    axes[1].set_xlabel("Number of snapshots")
    axes[1].set_ylabel("Init Loss")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Initialization Quality vs Snapshot Count", fontsize=13)
    fig.tight_layout()


def _plot_search_heatmap(search_rows: list[dict[str, float]], p_grid: list[float], kernel_grid: list[int]):
    if len(search_rows) == 0 or len(p_grid) == 1 and len(kernel_grid) == 1:
        return

    heatmap = torch.full((len(p_grid), len(kernel_grid)), float("nan"), dtype=torch.float32)
    for row in search_rows:
        i = p_grid.index(float(row["p"]))
        j = kernel_grid.index(int(row["kernel_size"]))
        heatmap[i, j] = float(row["mean_psnr_db"])

    fig, ax = plt.subplots(figsize=(1.8 * len(kernel_grid) + 2.0, 1.3 * len(p_grid) + 2.0))
    im = ax.imshow(heatmap.numpy(), cmap="viridis", aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(kernel_grid)), [str(k) for k in kernel_grid])
    ax.set_yticks(range(len(p_grid)), [f"{p:g}" for p in p_grid])
    ax.set_xlabel("Kernel Size")
    ax.set_ylabel("p")
    ax.set_title("Mean Init PSNR Sweep")
    finite_vals = heatmap[torch.isfinite(heatmap)]
    threshold = float(finite_vals.mean()) if finite_vals.numel() > 0 else 0.0

    for row in search_rows:
        i = p_grid.index(float(row["p"]))
        j = kernel_grid.index(int(row["kernel_size"]))
        value = float(row["mean_psnr_db"])
        color = "black" if value >= threshold else "white"
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color, fontsize=9)

    fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    fig.tight_layout()


def _write_csv(rows: list[dict[str, object]], output_path: Path):
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["snapshots", "init_psnr_db", "init_loss"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "snapshots": int(row["snapshots"]),
                    "init_psnr_db": float(row["init_psnr_db"]),
                    "init_loss": float(row["init_loss"]),
                }
            )


def _write_search_csv(search_rows: list[dict[str, float]], output_path: Path):
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["p", "kernel_size", "sigma", "mean_psnr_db", "final_psnr_db", "mean_loss"])
        writer.writeheader()
        for row in search_rows:
            writer.writerow(row)


@torch.no_grad()
def _evaluate_rows(
    args: argparse.Namespace,
    x_true: torch.Tensor,
    c1: torch.Tensor,
    cfg: dict[str, float],
    dtype,
    cdtype,
    device: torch.device,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for snapshot_count in range(1, args.snap_y1 + 1):
        physics = ReviewCodedDiffractionPhysics(c1_imgs=c1[:snapshot_count], dtype=dtype, cdtype=cdtype, device=device, normalize_operator=True)
        torch.manual_seed(args.seed + 1000 + snapshot_count)
        y = physics.measure(x_true, snr_db=args.snr_db)
        x_init = _build_initial_guess(
            y=y, physics=physics, init_name=args.x_init, seed=args.seed, dtype=dtype, cdtype=cdtype,
            project_init=bool(args.project_init), cfg=cfg, update_rule="unit_modulus_projected", init_power_iters=args.init_power_iters,
        )
        init_obs = physics.observe(x_init, y, cfg["eps"])
        init_psnr_db, x_init_aligned, _ = global_phase_psnr(xh=x_init, xt=x_true, reduce="mean", return_aligned=True, return_error=True)
        rows.append({"snapshots": snapshot_count, "init_psnr_db": float(init_psnr_db), "init_loss": float(_loss_from_obs(init_obs)), "x_init_aligned": x_init_aligned})
    return rows


def _summarize_rows(rows: list[dict[str, object]]) -> tuple[float, float, float]:
    mean_psnr_db = sum(float(row["init_psnr_db"]) for row in rows) / max(len(rows), 1)
    final_psnr_db = float(rows[-1]["init_psnr_db"])
    mean_loss = sum(float(row["init_loss"]) for row in rows) / max(len(rows), 1)
    return mean_psnr_db, final_psnr_db, mean_loss


def _is_better_search_result(candidate: dict[str, float], incumbent: dict[str, float] | None) -> bool:
    if incumbent is None:
        return True
    if float(candidate["mean_psnr_db"]) > float(incumbent["mean_psnr_db"]) + 1e-9:
        return True
    if float(candidate["mean_psnr_db"]) < float(incumbent["mean_psnr_db"]) - 1e-9:
        return False
    if float(candidate["final_psnr_db"]) > float(incumbent["final_psnr_db"]) + 1e-9:
        return True
    if float(candidate["final_psnr_db"]) < float(incumbent["final_psnr_db"]) - 1e-9:
        return False
    return float(candidate["mean_loss"]) < float(incumbent["mean_loss"])


@torch.no_grad()
def main(args: argparse.Namespace):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype, cdtype = get_dtypes(args.precision)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.results_dir) / f"init_debug_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    x_true, label_name = _load_stl10_example(data_dir=args.data_dir, n=args.n, sample_index=args.sample_index, cdtype=cdtype)
    x_true = x_true.to(device=device, dtype=cdtype)

    mask_generator = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    mask_generator.manual_seed(args.seed)
    c1 = gen_random_gaussian_masks(rng=mask_generator, n=args.n, snapshots=args.snap_y1, dtype=dtype, device=device)

    full_physics = ReviewCodedDiffractionPhysics(c1_imgs=c1, dtype=dtype, cdtype=cdtype, device=device, normalize_operator=True)
    torch.manual_seed(args.seed + 1000 + args.snap_y1)
    y_full = full_physics.measure(x_true, snr_db=args.snr_db)
    _plot_measurements(y_full)

    cfg = _default_init_cfg()
    cfg["init_truncated_p"] = float(args.init_truncated_p)
    cfg["init_truncated_kernel_size"] = float(_normalize_kernel_size(args.init_truncated_kernel_size))
    cfg["init_truncated_sigma"] = float(args.init_truncated_sigma)
    p_grid = _prepare_grid(args.init_truncated_p_grid if args.init_truncated_p_grid is not None else [args.init_truncated_p], lambda x: max(1.0, float(x)))
    kernel_grid = _prepare_grid(args.init_truncated_kernel_grid if args.init_truncated_kernel_grid is not None else [args.init_truncated_kernel_size], _normalize_kernel_size)
    search_rows: list[dict[str, float]] = []
    best_search_row: dict[str, float] | None = None
    best_rows: list[dict[str, object]] | None = None

    if args.x_init == "truncated_spectral" and (len(p_grid) > 1 or len(kernel_grid) > 1):
        for p in p_grid:
            for kernel_size in kernel_grid:
                trial_cfg = dict(cfg)
                trial_cfg["init_truncated_p"] = float(p)
                trial_cfg["init_truncated_kernel_size"] = float(kernel_size)
                rows = _evaluate_rows(args, x_true, c1, trial_cfg, dtype, cdtype, device)
                mean_psnr_db, final_psnr_db, mean_loss = _summarize_rows(rows)
                search_row = {
                    "p": float(p),
                    "kernel_size": int(kernel_size),
                    "sigma": float(trial_cfg["init_truncated_sigma"]),
                    "mean_psnr_db": float(mean_psnr_db),
                    "final_psnr_db": float(final_psnr_db),
                    "mean_loss": float(mean_loss),
                }
                search_rows.append(search_row)
                if _is_better_search_result(search_row, best_search_row):
                    best_search_row = search_row
                    best_rows = rows

        assert best_search_row is not None and best_rows is not None
        cfg["init_truncated_p"] = float(best_search_row["p"])
        cfg["init_truncated_kernel_size"] = float(best_search_row["kernel_size"])
        rows = best_rows
    else:
        rows = _evaluate_rows(args, x_true, c1, cfg, dtype, cdtype, device)

    _plot_gt_and_recons(x_true, rows, label_name, best_search_row)
    _plot_metrics(rows)
    _plot_search_heatmap(search_rows, p_grid, kernel_grid)
    plt.show()
    _write_csv(rows, output_dir / "init_metrics.csv")
    if len(search_rows) > 0:
        _write_search_csv(search_rows, output_dir / "init_search.csv")

    (output_dir / "run_config.json").write_text(json.dumps({
        "n": args.n, "snap_y1": args.snap_y1, "x_init": args.x_init, "project_init": bool(args.project_init),
        "init_power_iters": args.init_power_iters, "dataset": "STL10", "phase_mode": "signed_pi",
        "sample_index": args.sample_index, "label_name": label_name, "data_dir": args.data_dir,
        "snr_db": args.snr_db, "seed": args.seed, "precision": args.precision, "device": str(device),
        "selected_init_truncated_p": float(cfg["init_truncated_p"]),
        "selected_init_truncated_kernel_size": int(cfg["init_truncated_kernel_size"]),
        "selected_init_truncated_sigma": float(cfg["init_truncated_sigma"]),
        "init_truncated_p_grid": p_grid, "init_truncated_kernel_grid": kernel_grid,
    }, indent=2), encoding="utf-8")

    best = max(rows, key=lambda row: float(row["init_psnr_db"]))
    print(f"CSV/config saved to: {output_dir.as_posix()}")
    print(f"Using STL10 test image index {args.sample_index} with label '{label_name}'.")
    if best_search_row is not None:
        print(
            f"Best truncated-spectral config by mean PSNR: p={float(best_search_row['p']):g}, "
            f"kernel={int(best_search_row['kernel_size'])}, sigma={float(best_search_row['sigma']):g}."
        )
    print(
        f"Best init PSNR = {float(best['init_psnr_db']):.4f} dB "
        f"at {int(best['snapshots'])} snapshots."
    )


if __name__ == "__main__":
    parser = build_argparser()
    main(parser.parse_args())
