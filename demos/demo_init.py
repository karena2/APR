from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from blocks.init import robust_spectral as _robust_spectral  # noqa: F401
from blocks.init import truncated_spectral as _truncated_spectral  # noqa: F401
from blocks.init import null as _null  # noqa: F401
from blocks.init import orthogonality_promoting as _orthogonality_promoting  # noqa: F401
from blocks.init import bregman_spectral as _bregman_spectral  # noqa: F401
from blocks.init import learned_spectral as _learned_spectral  # noqa: F401
from blocks.init import DEFAULT_INITIALIZER_PORTFOLIO, INITIALIZER_CHOICES
from blocks.init.base import INITIALIZER_REGISTRY
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from utils.common import gen_random_gaussian_masks, get_dtypes
from utils.io import ensure_parent_dir, write_json
from utils.metrics import align_to_ground_truth, compute_global_phase_psnr, phase_image
from utils.data import iter_phase_samples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare only CDP initializers on the same measurements.")
    parser.add_argument(
        "--inits",
        nargs="+",
        default=DEFAULT_INITIALIZER_PORTFOLIO,
        choices=INITIALIZER_CHOICES,
    )
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--num-masks", type=int, default=8)
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--dataset-name", type=str, default="STL10")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--sample-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--save-dir", type=str, default="./runs/demo_init")
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-project", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init-truncated-spectral-alpha", type=float, default=None)
    parser.add_argument("--init-robust-truncated-p", type=float, default=None)
    parser.add_argument("--init-truncated-p", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=3)
    parser.add_argument("--init-truncated-sigma", type=float, default=1.0)
    parser.add_argument("--init-null-frac", type=float, default=0.5)
    parser.add_argument("--init-orthogonal-frac", type=float, default=0.5)
    parser.add_argument("--init-bregman-divergence", type=str, default=CDPConfig().init_bregman_divergence, choices=["kl", "poisson", "itakura_saito", "l2"])
    parser.add_argument("--init-bregman-tail", type=str, default=CDPConfig().init_bregman_tail, choices=["upper", "lower", "two_sided"])
    parser.add_argument("--init-bregman-keep-frac", type=float, default=CDPConfig().init_bregman_keep_frac)
    parser.add_argument("--init-bregman-clip-quantile", type=float, default=CDPConfig().init_bregman_clip_quantile)
    parser.add_argument("--init-learned-model-path", type=str, default=CDPConfig().init_learned_model_path)
    parser.add_argument("--init-learned-input", type=str, default=CDPConfig().init_learned_input, choices=["log_intensity", "sqrt_intensity", "intensity"])
    parser.add_argument("--eps", type=float, default=1e-8)
    return parser


def _build_config(args: argparse.Namespace, init_name: str, save_dir: str) -> CDPConfig:
    defaults = CDPConfig()
    deprecated_trunc_p = args.init_truncated_p
    init_truncated_spectral_alpha = args.init_truncated_spectral_alpha
    if init_truncated_spectral_alpha is None:
        init_truncated_spectral_alpha = (
            deprecated_trunc_p if deprecated_trunc_p is not None else defaults.init_truncated_spectral_alpha
        )
    init_robust_truncated_p = args.init_robust_truncated_p
    if init_robust_truncated_p is None:
        init_robust_truncated_p = deprecated_trunc_p if deprecated_trunc_p is not None else defaults.init_robust_truncated_p
    return CDPConfig(
        init=init_name,
        solver="ap",
        prior="none",
        likelihood="amplitude_l2",
        image_size=args.image_size,
        num_masks=args.num_masks,
        max_iters=0,
        init_power_iters=args.init_power_iters,
        init_project=args.init_project,
        init_truncated_spectral_alpha=init_truncated_spectral_alpha,
        init_robust_truncated_p=init_robust_truncated_p,
        init_truncated_kernel_size=args.init_truncated_kernel_size,
        init_truncated_sigma=args.init_truncated_sigma,
        init_null_frac=args.init_null_frac,
        init_orthogonal_frac=args.init_orthogonal_frac,
        init_bregman_divergence=args.init_bregman_divergence,
        init_bregman_tail=args.init_bregman_tail,
        init_bregman_keep_frac=args.init_bregman_keep_frac,
        init_bregman_clip_quantile=args.init_bregman_clip_quantile,
        init_learned_model_path=args.init_learned_model_path,
        init_learned_input=args.init_learned_input,
        eps=args.eps,
        snr_db=args.snr_db,
        seed=args.seed,
        precision=args.precision,
        device=args.device,
        dataset_name=args.dataset_name,
        split=args.split,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        save_dir=save_dir,
    )


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _make_operator(args: argparse.Namespace, device: torch.device, dtype, cdtype) -> tuple[CDPOperator, torch.Tensor]:
    rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    rng.manual_seed(int(args.seed))
    masks = gen_random_gaussian_masks(
        rng=rng,
        n=args.image_size,
        snapshots=args.num_masks,
        dtype=dtype,
        device=device,
    )
    operator = CDPOperator(
        masks=masks,
        dtype=dtype,
        cdtype=cdtype,
        device=device,
        normalize=True,
    )
    return operator, masks


def _make_synthetic_samples(sample_indices: list[int], image_size: int, cdtype, device: torch.device, seed: int):
    for sample_index in sample_indices:
        gen = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
        gen.manual_seed(int(seed) + 10_000 + int(sample_index))
        phase = 2.0 * torch.pi * torch.rand((1, image_size * image_size), generator=gen, device=device) - torch.pi
        x_true = torch.exp(1j * phase).to(dtype=cdtype)
        yield int(sample_index), x_true, f"synthetic_{sample_index}"


def _iter_samples(args: argparse.Namespace, cdtype, device: torch.device):
    sample_indices = [int(idx) for idx in args.sample_indices]
    if args.synthetic:
        yield from _make_synthetic_samples(sample_indices, args.image_size, cdtype, device, args.seed)
        return
    for sample_index, x_true, label_name in iter_phase_samples(
        dataset_name=args.dataset_name,
        data_dir=args.data_dir,
        image_size=args.image_size,
        split=args.split,
        sample_indices=sample_indices,
        batch_size=args.batch_size,
        cdtype=cdtype,
    ):
        yield int(sample_index), x_true.to(device=device, dtype=cdtype), label_name


def _initializer_loss(x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, eps: float) -> float:
    obs = operator.observe(x, y, eps)
    return float(0.5 * obs.residual_amplitude.square().mean().item())


def _write_rows_csv(rows: list[dict[str, object]], path: Path) -> None:
    ensure_parent_dir(path)
    fieldnames = ["sample_index", "label_name", "init", "init_psnr_db", "init_loss"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_summary_csv(rows: list[dict[str, object]], path: Path) -> None:
    ensure_parent_dir(path)
    fieldnames = ["rank", "init", "mean_init_psnr_db", "mean_init_loss", "best_init_psnr_db", "num_samples"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            writer.writerow({"rank": rank, **{key: row.get(key) for key in fieldnames if key != "rank"}})


def _save_sample_plot(
    sample_index: int,
    label_name: str,
    x_true: torch.Tensor,
    init_rows: list[dict[str, object]],
    image_size: int,
    output_dir: Path,
) -> str | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return None

    cols = len(init_rows) + 1
    fig, axes = plt.subplots(1, cols, figsize=(4.0 * cols, 4.2))
    if not isinstance(axes, (list, tuple)):
        axes = [axes] if not hasattr(axes, "flat") else list(axes.flat)

    axes[0].imshow(phase_image(x_true, image_size), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[0].set_title(f"GT\n{label_name}")
    axes[0].axis("off")

    for idx, row in enumerate(init_rows, start=1):
        x_init = row["x_init_aligned"]
        axes[idx].imshow(phase_image(x_init, image_size), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        axes[idx].set_title(f"{row['init']}\nPSNR={float(row['init_psnr_db']):.2f} dB")
        axes[idx].axis("off")

    fig.tight_layout()
    output_path = output_dir / f"sample_{sample_index}_comparison.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path.as_posix()


def main() -> None:
    args = build_parser().parse_args()
    device = _resolve_device(args.device)
    dtype, cdtype = get_dtypes(args.precision)
    operator, masks = _make_operator(args, device, dtype, cdtype)
    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_run_rows: list[dict[str, object]] = []
    sample_reports: list[dict[str, object]] = []

    for sample_index, x_true, label_name in _iter_samples(args, cdtype, device):
        y = operator.measure(x_true, snr_db=args.snr_db)
        sample_rows: list[dict[str, object]] = []

        for init_name in args.inits:
            cfg = _build_config(args, init_name=init_name, save_dir=str(output_dir / init_name))
            initializer = INITIALIZER_REGISTRY.build(init_name)
            x_init = initializer.build(y, operator, cfg)
            x_init_aligned = align_to_ground_truth(x_init, x_true)
            row = {
                "sample_index": int(sample_index),
                "label_name": label_name,
                "init": initializer.name,
                "init_psnr_db": compute_global_phase_psnr(x_init, x_true),
                "init_loss": _initializer_loss(x_init, y, operator, cfg.eps),
                "x_init_aligned": x_init_aligned.detach().clone(),
            }
            sample_rows.append(row)
            per_run_rows.append({key: value for key, value in row.items() if key != "x_init_aligned"})

        sample_rows.sort(key=lambda row: (-float(row["init_psnr_db"]), float(row["init_loss"])))
        plot_path = _save_sample_plot(
            sample_index=sample_index,
            label_name=label_name,
            x_true=x_true,
            init_rows=sample_rows,
            image_size=args.image_size,
            output_dir=output_dir,
        )
        sample_reports.append(
            {
                "sample_index": int(sample_index),
                "label_name": label_name,
                "plot": plot_path,
                "results": [{key: value for key, value in row.items() if key != "x_init_aligned"} for row in sample_rows],
            }
        )

    grouped: dict[str, list[dict[str, object]]] = {}
    for row in per_run_rows:
        grouped.setdefault(str(row["init"]), []).append(row)

    summary_rows = []
    for init_name, rows in grouped.items():
        summary_rows.append(
            {
                "init": init_name,
                "mean_init_psnr_db": float(mean(float(row["init_psnr_db"]) for row in rows)),
                "mean_init_loss": float(mean(float(row["init_loss"]) for row in rows)),
                "best_init_psnr_db": float(max(float(row["init_psnr_db"]) for row in rows)),
                "num_samples": len(rows),
            }
        )
    summary_rows.sort(key=lambda row: (-float(row["mean_init_psnr_db"]), float(row["mean_init_loss"])))

    report = {
        "config": {
            **asdict(
                CDPConfig(
                    image_size=args.image_size,
                    num_masks=args.num_masks,
                    snr_db=args.snr_db,
                    seed=args.seed,
                    precision=args.precision,
                    device=args.device,
                    dataset_name=args.dataset_name,
                    split=args.split,
                    batch_size=args.batch_size,
                    data_dir=args.data_dir,
                    save_dir=args.save_dir,
                    init_power_iters=args.init_power_iters,
                    init_project=args.init_project,
                    init_truncated_spectral_alpha=(
                        args.init_truncated_spectral_alpha
                        if args.init_truncated_spectral_alpha is not None
                        else (
                            args.init_truncated_p
                            if args.init_truncated_p is not None
                            else CDPConfig().init_truncated_spectral_alpha
                        )
                    ),
                    init_robust_truncated_p=(
                        args.init_robust_truncated_p
                        if args.init_robust_truncated_p is not None
                        else (args.init_truncated_p if args.init_truncated_p is not None else CDPConfig().init_robust_truncated_p)
                    ),
                    init_truncated_kernel_size=args.init_truncated_kernel_size,
                    init_truncated_sigma=args.init_truncated_sigma,
                    init_null_frac=args.init_null_frac,
                    init_orthogonal_frac=args.init_orthogonal_frac,
                    init_bregman_divergence=args.init_bregman_divergence,
                    init_bregman_tail=args.init_bregman_tail,
                    init_bregman_keep_frac=args.init_bregman_keep_frac,
                    init_bregman_clip_quantile=args.init_bregman_clip_quantile,
                    init_learned_model_path=args.init_learned_model_path,
                    init_learned_input=args.init_learned_input,
                    eps=args.eps,
                )
            ),
            "inits": list(args.inits),
            "sample_indices": [int(idx) for idx in args.sample_indices],
            "synthetic": bool(args.synthetic),
            "device_resolved": str(device),
            "mask_shape": list(masks.shape),
        },
        "summary": summary_rows,
        "samples": sample_reports,
    }

    write_json(report, output_dir / "report.json")
    _write_rows_csv(per_run_rows, output_dir / "per_run.csv")
    _write_summary_csv(summary_rows, output_dir / "summary.csv")

    print(json.dumps(report["summary"], indent=2))
    print(f"Saved demo outputs to: {output_dir.as_posix()}")


if __name__ == "__main__":
    main()
