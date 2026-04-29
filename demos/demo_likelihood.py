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

from blocks.init import truncated_spectral as _truncated_spectral  # noqa: F401
from blocks.init import null as _null  # noqa: F401
from blocks.init import orthogonality_promoting as _orthogonality_promoting  # noqa: F401
from blocks.init import bregman_spectral as _bregman_spectral  # noqa: F401
from blocks.init import INITIALIZER_CHOICES
from blocks.likelihoods import DEFAULT_LIKELIHOOD_PORTFOLIO, LIKELIHOOD_CHOICES  # noqa: F401
from blocks.priors import identity as _identity_prior  # noqa: F401
from blocks.solvers import SOLVER_CHOICES
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from experiment import CDPExperiment
from utils.artifacts import save_history_plot, save_reconstruction_plot, write_history_csv
from utils.common import gen_random_gaussian_masks, get_dtypes
from utils.data import iter_phase_samples
from utils.io import ensure_parent_dir, write_json
from utils.metrics import align_to_ground_truth, phase_image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare the gaussian-regime CDP likelihood portfolio using the same initializer and solver."
    )
    parser.add_argument(
        "--likelihoods",
        nargs="+",
        default=DEFAULT_LIKELIHOOD_PORTFOLIO,
        choices=LIKELIHOOD_CHOICES,
    )
    parser.add_argument("--init", type=str, default=CDPConfig().init, choices=INITIALIZER_CHOICES)
    parser.add_argument("--solver", type=str, default="amplitude_flow", choices=SOLVER_CHOICES)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--num-masks", type=int, default=8)
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--measurement-noise", type=str, default="gaussian", choices=["none", "gaussian", "poisson", "poisson_gaussian", "outliers"])
    parser.add_argument("--photon-scale", type=float, default=50.0)
    parser.add_argument("--outlier-frac", type=float, default=0.01)
    parser.add_argument("--outlier-scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--dataset-name", type=str, default="STL10")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--sample-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--save-dir", type=str, default="./runs/demo_likelihood")
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--step-size", type=float, default=1.0)
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-project", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init-truncated-spectral-alpha", type=float, default=None)
    parser.add_argument("--init-robust-truncated-p", type=float, default=None)
    parser.add_argument("--init-truncated-p", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=3)
    parser.add_argument("--init-truncated-sigma", type=float, default=1.0)
    parser.add_argument("--init-null-frac", type=float, default=CDPConfig().init_null_frac)
    parser.add_argument("--init-orthogonal-frac", type=float, default=CDPConfig().init_orthogonal_frac)
    parser.add_argument("--init-bregman-divergence", type=str, default=CDPConfig().init_bregman_divergence, choices=["kl", "poisson", "itakura_saito", "l2"])
    parser.add_argument("--init-bregman-tail", type=str, default=CDPConfig().init_bregman_tail, choices=["upper", "lower", "two_sided"])
    parser.add_argument("--init-bregman-keep-frac", type=float, default=CDPConfig().init_bregman_keep_frac)
    parser.add_argument("--init-bregman-clip-quantile", type=float, default=CDPConfig().init_bregman_clip_quantile)
    parser.add_argument("--init-learned-model-path", type=str, default=CDPConfig().init_learned_model_path)
    parser.add_argument("--init-learned-input", type=str, default=CDPConfig().init_learned_input, choices=["log_intensity", "sqrt_intensity", "intensity"])
    parser.add_argument("--robust-loss", type=str, default=CDPConfig().robust_loss, choices=["huber", "lad"])
    parser.add_argument("--robust-delta", type=float, default=CDPConfig().robust_delta)
    parser.add_argument("--gaussian-noise-var", type=float, default=CDPConfig().gaussian_noise_var)
    parser.add_argument("--gaussian-prox-iters", type=int, default=CDPConfig().gaussian_prox_iters)
    parser.add_argument("--poisson-eps", type=float, default=1e-8)
    parser.add_argument("--poisson-gaussian-read-noise-var", type=float, default=CDPConfig().poisson_gaussian_read_noise_var)
    parser.add_argument("--poisson-gaussian-background", type=float, default=CDPConfig().poisson_gaussian_background)
    parser.add_argument("--poisson-gaussian-prox-iters", type=int, default=CDPConfig().poisson_gaussian_prox_iters)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--raar-beta", type=float, default=0.5)
    parser.add_argument("--hio-beta", type=float, default=0.9)
    parser.add_argument("--amplitude-flow-gamma", type=float, default=0.7)
    parser.add_argument("--admm-rho", type=float, default=1.0)
    parser.add_argument("--phasemax-step", type=float, default=0.1)
    return parser


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _build_config(args: argparse.Namespace, likelihood_name: str, save_dir: str) -> CDPConfig:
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
        init=args.init,
        solver=args.solver,
        prior="none",
        likelihood=likelihood_name,
        image_size=args.image_size,
        num_masks=args.num_masks,
        max_iters=args.max_iters,
        step_size=args.step_size,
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
        robust_loss=args.robust_loss,
        robust_delta=args.robust_delta,
        gaussian_noise_var=args.gaussian_noise_var,
        gaussian_prox_iters=args.gaussian_prox_iters,
        poisson_eps=args.poisson_eps,
        poisson_gaussian_read_noise_var=args.poisson_gaussian_read_noise_var,
        poisson_gaussian_background=args.poisson_gaussian_background,
        poisson_gaussian_prox_iters=args.poisson_gaussian_prox_iters,
        eps=args.eps,
        raar_beta=args.raar_beta,
        hio_beta=args.hio_beta,
        amplitude_flow_gamma=args.amplitude_flow_gamma,
        admm_rho=args.admm_rho,
        phasemax_step=args.phasemax_step,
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
        gen.manual_seed(int(seed) + 30_000 + int(sample_index))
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


def _measure_sample(
    args: argparse.Namespace,
    operator: CDPOperator,
    x_true: torch.Tensor,
    sample_index: int,
    device: torch.device,
) -> torch.Tensor:
    noise_rng = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    noise_rng.manual_seed(int(args.seed) + 1_000_003 * int(sample_index))
    clean = operator.intensity(x_true).clamp_min(0.0)
    noise_model = str(args.measurement_noise)
    if noise_model == "none":
        return clean
    if noise_model == "gaussian":
        return operator.measure(x_true, snr_db=args.snr_db, rng=noise_rng)

    photon_scale = max(float(args.photon_scale), float(args.eps))
    if noise_model == "poisson":
        return torch.poisson(clean * photon_scale, generator=noise_rng) / photon_scale

    if noise_model == "poisson_gaussian":
        background = float(args.poisson_gaussian_background)
        mean_counts = (clean + background).clamp_min(0.0) * photon_scale
        counts = torch.poisson(mean_counts, generator=noise_rng) / photon_scale
        read_std = torch.sqrt(
            torch.tensor(
                max(float(args.poisson_gaussian_read_noise_var), float(args.eps)),
                dtype=clean.dtype,
                device=clean.device,
            )
        )
        read_noise = torch.randn(clean.shape, generator=noise_rng, dtype=clean.dtype, device=clean.device) * read_std
        return counts + read_noise

    y = operator.measure(x_true, snr_db=args.snr_db, rng=noise_rng)
    outlier_frac = min(max(float(args.outlier_frac), 0.0), 1.0)
    if outlier_frac <= 0.0:
        return y
    mask = torch.rand(y.shape, generator=noise_rng, dtype=y.dtype, device=y.device) < outlier_frac
    hot = float(args.outlier_scale) * y.mean().clamp_min(float(args.eps))
    return torch.where(mask, y + hot, y)


def _write_rows_csv(rows: list[dict[str, object]], path: Path) -> None:
    ensure_parent_dir(path)
    fieldnames = [
        "sample_index",
        "label_name",
        "likelihood",
        "init_psnr_db",
        "final_psnr_db",
        "best_psnr_db",
        "final_loss",
        "history_length",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_summary_csv(rows: list[dict[str, object]], path: Path) -> None:
    ensure_parent_dir(path)
    fieldnames = ["rank", "likelihood", "mean_init_psnr_db", "mean_final_psnr_db", "mean_best_psnr_db", "mean_final_loss", "num_samples"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            writer.writerow({"rank": rank, **{key: row.get(key) for key in fieldnames if key != "rank"}})


def _save_likelihood_comparison_plot(
    sample_index: int,
    label_name: str,
    x_true: torch.Tensor,
    init_name: str,
    solver_name: str,
    init_psnr_db: float | None,
    likelihood_rows: list[dict[str, object]],
    image_size: int,
    output_dir: Path,
) -> str | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return None

    cols = len(likelihood_rows) + 2
    fig, axes = plt.subplots(1, cols, figsize=(4.0 * cols, 5.6))
    if not isinstance(axes, (list, tuple)):
        axes = [axes] if not hasattr(axes, "flat") else list(axes.flat)

    axes[0].imshow(phase_image(x_true, image_size), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[0].set_title(f"GT\n{label_name}")
    axes[0].axis("off")

    x_init = align_to_ground_truth(likelihood_rows[0]["x_init"], x_true)
    init_lines = [init_name]
    if init_psnr_db is not None:
        init_lines.append(f"PSNR={float(init_psnr_db):.2f} dB")
    axes[1].imshow(phase_image(x_init, image_size), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[1].set_title("\n".join(init_lines))
    axes[1].axis("off")

    for idx, row in enumerate(likelihood_rows, start=2):
        x_hat_aligned = align_to_ground_truth(row["x_hat"], x_true)
        axes[idx].imshow(phase_image(x_hat_aligned, image_size), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        title_lines = [str(row["likelihood"])]
        if row["final_psnr_db"] is not None:
            title_lines.append(f"PSNR={float(row['final_psnr_db']):.2f} dB")
        if row["final_loss"] is not None:
            title_lines.append(f"Loss={float(row['final_loss']):.3e}")
        axes[idx].set_title("\n".join(title_lines))
        axes[idx].axis("off")

    fig.suptitle(f"{label_name} | init={init_name} | solver={solver_name}", fontsize=12)
    fig.tight_layout()
    output_path = output_dir / f"sample_{sample_index}_likelihood_comparison.png"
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
        y = _measure_sample(args, operator, x_true, int(sample_index), device)
        sample_dir = output_dir / f"sample_{sample_index}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        sample_rows: list[dict[str, object]] = []

        for likelihood_name in args.likelihoods:
            run_dir = sample_dir / likelihood_name
            cfg = _build_config(args, likelihood_name=likelihood_name, save_dir=str(run_dir))
            experiment = CDPExperiment(cfg)
            x_hat, state = experiment.run(y, operator, x_true=x_true)

            history_csv = write_history_csv(state.history, run_dir / "history.csv")
            history_plot = save_history_plot(state.history, run_dir / "history.png")
            recon_plot = save_reconstruction_plot(
                x_true=x_true,
                x_init=state.metadata["x_init"],
                x_hat=x_hat,
                image_size=args.image_size,
                path=run_dir / "reconstruction.png",
                title=f"{label_name} | init={args.init} | solver={args.solver} | likelihood={likelihood_name}",
                init_psnr_db=float(state.history["psnr"][0]) if state.history.get("psnr") else None,
                final_psnr_db=float(state.history["psnr"][-1]) if state.history.get("psnr") else None,
                final_loss=float(state.history["loss"][-1]) if state.history.get("loss") else None,
            )

            row = {
                "sample_index": int(sample_index),
                "label_name": label_name,
                "likelihood": likelihood_name,
                "init_psnr_db": float(state.history["psnr"][0]) if state.history.get("psnr") else None,
                "final_psnr_db": float(state.history["psnr"][-1]) if state.history.get("psnr") else None,
                "best_psnr_db": float(max(state.history["psnr"])) if state.history.get("psnr") else None,
                "final_loss": float(state.history["loss"][-1]) if state.history.get("loss") else None,
                "history_length": len(state.history.get("iter", [])),
                "x_init": state.metadata["x_init"].detach().clone(),
                "x_hat": x_hat.detach().clone(),
                "artifacts": {
                    "history_csv": history_csv.as_posix(),
                    "history_plot": history_plot.as_posix() if history_plot is not None else None,
                    "reconstruction_plot": recon_plot.as_posix() if recon_plot is not None else None,
                },
            }
            sample_rows.append(row)
            per_run_rows.append({key: value for key, value in row.items() if key not in {"artifacts", "x_init", "x_hat"}})

        sample_rows.sort(
            key=lambda row: (
                -float(row["final_psnr_db"]) if row["final_psnr_db"] is not None else float("inf"),
                float(row["final_loss"]) if row["final_loss"] is not None else float("inf"),
            )
        )
        comparison_plot = _save_likelihood_comparison_plot(
            sample_index=int(sample_index),
            label_name=label_name,
            x_true=x_true,
            init_name=args.init,
            solver_name=args.solver,
            init_psnr_db=sample_rows[0]["init_psnr_db"] if sample_rows else None,
            likelihood_rows=sample_rows,
            image_size=args.image_size,
            output_dir=sample_dir,
        )
        sample_reports.append(
            {
                "sample_index": int(sample_index),
                "label_name": label_name,
                "comparison_plot": comparison_plot,
                "results": [
                    {key: value for key, value in row.items() if key not in {"x_init", "x_hat"}}
                    for row in sample_rows
                ],
            }
        )

    grouped: dict[str, list[dict[str, object]]] = {}
    for row in per_run_rows:
        grouped.setdefault(str(row["likelihood"]), []).append(row)

    summary_rows = []
    for likelihood_name, rows in grouped.items():
        summary_rows.append(
            {
                "likelihood": likelihood_name,
                "mean_init_psnr_db": float(mean(float(row["init_psnr_db"]) for row in rows if row["init_psnr_db"] is not None)),
                "mean_final_psnr_db": float(mean(float(row["final_psnr_db"]) for row in rows if row["final_psnr_db"] is not None)),
                "mean_best_psnr_db": float(mean(float(row["best_psnr_db"]) for row in rows if row["best_psnr_db"] is not None)),
                "mean_final_loss": float(mean(float(row["final_loss"]) for row in rows if row["final_loss"] is not None)),
                "num_samples": len(rows),
            }
        )
    summary_rows.sort(key=lambda row: (-float(row["mean_final_psnr_db"]), float(row["mean_final_loss"])))

    report = {
        "config": {
            **asdict(
                CDPConfig(
                    init=args.init,
                    solver=args.solver,
                    image_size=args.image_size,
                    num_masks=args.num_masks,
                    max_iters=args.max_iters,
                    step_size=args.step_size,
                    raar_beta=args.raar_beta,
                    hio_beta=args.hio_beta,
                    amplitude_flow_gamma=args.amplitude_flow_gamma,
                    admm_rho=args.admm_rho,
                    phasemax_step=args.phasemax_step,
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
                    robust_loss=args.robust_loss,
                    robust_delta=args.robust_delta,
                    gaussian_noise_var=args.gaussian_noise_var,
                    gaussian_prox_iters=args.gaussian_prox_iters,
                    poisson_eps=args.poisson_eps,
                    poisson_gaussian_read_noise_var=args.poisson_gaussian_read_noise_var,
                    poisson_gaussian_background=args.poisson_gaussian_background,
                    poisson_gaussian_prox_iters=args.poisson_gaussian_prox_iters,
                    eps=args.eps,
                    snr_db=args.snr_db,
                    seed=args.seed,
                    precision=args.precision,
                    device=args.device,
                    dataset_name=args.dataset_name,
                    split=args.split,
                    batch_size=args.batch_size,
                    data_dir=args.data_dir,
                    save_dir=args.save_dir,
                )
            ),
            "likelihoods": list(args.likelihoods),
            "sample_indices": [int(idx) for idx in args.sample_indices],
            "synthetic": bool(args.synthetic),
            "measurement_noise": str(args.measurement_noise),
            "photon_scale": float(args.photon_scale),
            "outlier_frac": float(args.outlier_frac),
            "outlier_scale": float(args.outlier_scale),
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
