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

from cdp_pr.blocks.init import robust_spectral as _robust_spectral  # noqa: F401
from cdp_pr.blocks.init import spectral as _spectral  # noqa: F401
from cdp_pr.blocks.init import null as _null  # noqa: F401
from cdp_pr.blocks.init import orthogonality_promoting as _orthogonality_promoting  # noqa: F401
from cdp_pr.blocks.likelihoods import amplitude_l2 as _amplitude_l2  # noqa: F401
from cdp_pr.blocks.likelihoods import huber as _huber  # noqa: F401
from cdp_pr.blocks.likelihoods import poisson as _poisson  # noqa: F401
from cdp_pr.blocks.priors import diffusion_adapter as _diffusion  # noqa: F401
from cdp_pr.blocks.priors import drunet_legacy as _drunet_legacy  # noqa: F401
from cdp_pr.blocks.priors import identity as _identity_prior  # noqa: F401
from cdp_pr.blocks.priors import latent_generator_adapter as _latent_generator  # noqa: F401
from cdp_pr.blocks.priors import tv_legacy as _tv_legacy  # noqa: F401
from cdp_pr.blocks.refiners import none as _none_refiner  # noqa: F401
from cdp_pr.blocks.solvers import admm as _admm  # noqa: F401
from cdp_pr.blocks.solvers import ap as _ap  # noqa: F401
from cdp_pr.blocks.solvers import raar as _raar  # noqa: F401
from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator
from cdp_pr.experiment import CDPExperiment
from cdp_pr.utils.artifacts import save_history_plot, save_reconstruction_plot, write_history_csv
from cdp_pr.utils.data import iter_phase_samples
from cdp_pr.utils.io import ensure_parent_dir, write_json
from utils import gen_random_gaussian_masks, get_dtypes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare CDP priors using the same initializer, solver, likelihood and refiner.")
    parser.add_argument(
        "--priors",
        nargs="+",
        default=["none", "tv_legacy"],
        choices=["none", "tv_legacy", "drunet_legacy", "diffusion", "latent_generator"],
    )
    parser.add_argument("--init", type=str, default="robust_spectral", choices=["spectral", "robust_spectral", "null_init", "orthogonality_promoting"])
    parser.add_argument("--solver", type=str, default="admm", choices=["ap", "raar", "admm"])
    parser.add_argument("--likelihood", type=str, default="amplitude_l2", choices=["amplitude_l2", "poisson", "huber"])
    parser.add_argument("--refiner", type=str, default="none", choices=["none", "consensus", "langevin"])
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
    parser.add_argument("--save-dir", type=str, default="./runs/cdp_pr/demo_prior")
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--step-size", type=float, default=1.0)
    parser.add_argument("--admm-rho", type=float, default=0.5)
    parser.add_argument("--prior-strength", type=float, default=0.02)
    parser.add_argument("--prior-every", type=int, default=1)
    parser.add_argument("--prior-domain", type=str, default="phase", choices=["phase", "cossin"])
    parser.add_argument("--tv-iters", type=int, default=50)
    parser.add_argument("--deep-prior-pretrained", type=str, default="none")
    parser.add_argument("--diffusion-backbone", type=str, default="adm", choices=["adm"])
    parser.add_argument("--latent-backbone", type=str, default="autoencoder", choices=["autoencoder"])
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--latent-mid-dim", type=int, default=512)
    parser.add_argument("--latent-steps", type=int, default=50)
    parser.add_argument("--latent-lr", type=float, default=1e-2)
    parser.add_argument("--latent-model-path", type=str, default="none")
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-project", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--init-truncated-p", type=float, default=3.0)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=3)
    parser.add_argument("--init-truncated-sigma", type=float, default=1.0)
    parser.add_argument("--init-null-frac", type=float, default=0.5)
    parser.add_argument("--init-orthogonal-frac", type=float, default=0.5)
    parser.add_argument("--huber-delta", type=float, default=0.05)
    parser.add_argument("--poisson-eps", type=float, default=1e-8)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--raar-beta", type=float, default=0.5)
    parser.add_argument("--refiner-steps", type=int, default=10)
    parser.add_argument("--refiner-step-size", type=float, default=1e-2)
    parser.add_argument("--refiner-noise-std", type=float, default=1e-3)
    parser.add_argument("--consensus-weight-z", type=float, default=1.0)
    parser.add_argument("--consensus-weight-field", type=float, default=1.0)
    return parser


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _build_config(args: argparse.Namespace, prior_name: str, save_dir: str) -> CDPConfig:
    return CDPConfig(
        init=args.init,
        solver=args.solver,
        prior=prior_name,
        likelihood=args.likelihood,
        refiner=args.refiner,
        image_size=args.image_size,
        num_masks=args.num_masks,
        max_iters=args.max_iters,
        step_size=args.step_size,
        admm_rho=args.admm_rho,
        prior_strength=args.prior_strength,
        prior_every=args.prior_every,
        prior_domain=args.prior_domain,
        tv_iters=args.tv_iters,
        deep_prior_pretrained=args.deep_prior_pretrained,
        diffusion_backbone=args.diffusion_backbone,
        latent_backbone=args.latent_backbone,
        latent_dim=args.latent_dim,
        latent_mid_dim=args.latent_mid_dim,
        latent_steps=args.latent_steps,
        latent_lr=args.latent_lr,
        latent_model_path=args.latent_model_path,
        init_power_iters=args.init_power_iters,
        init_project=args.init_project,
        init_truncated_p=args.init_truncated_p,
        init_truncated_kernel_size=args.init_truncated_kernel_size,
        init_truncated_sigma=args.init_truncated_sigma,
        init_null_frac=args.init_null_frac,
        init_orthogonal_frac=args.init_orthogonal_frac,
        huber_delta=args.huber_delta,
        poisson_eps=args.poisson_eps,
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
        legacy_options={"raar_beta": float(args.raar_beta)},
        refiner_steps=args.refiner_steps,
        refiner_step_size=args.refiner_step_size,
        refiner_noise_std=args.refiner_noise_std,
        consensus_weight_z=args.consensus_weight_z,
        consensus_weight_field=args.consensus_weight_field,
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
        gen.manual_seed(int(seed) + 50_000 + int(sample_index))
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


def _write_rows_csv(rows: list[dict[str, object]], path: Path) -> None:
    ensure_parent_dir(path)
    fieldnames = [
        "sample_index",
        "label_name",
        "prior",
        "init_psnr_db",
        "final_psnr_db",
        "refined_psnr_db",
        "final_loss",
        "refined_loss",
        "history_length",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_summary_csv(rows: list[dict[str, object]], path: Path) -> None:
    ensure_parent_dir(path)
    fieldnames = [
        "rank",
        "prior",
        "mean_init_psnr_db",
        "mean_final_psnr_db",
        "mean_refined_psnr_db",
        "mean_final_loss",
        "mean_refined_loss",
        "num_samples",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            writer.writerow({"rank": rank, **{key: row.get(key) for key in fieldnames if key != "rank"}})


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
        sample_dir = output_dir / f"sample_{sample_index}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        sample_rows: list[dict[str, object]] = []

        for prior_name in args.priors:
            run_dir = sample_dir / prior_name
            cfg = _build_config(args, prior_name=prior_name, save_dir=str(run_dir))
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
                title=f"{label_name} | init={args.init} | solver={args.solver} | likelihood={args.likelihood} | prior={prior_name}",
                init_psnr_db=float(state.history["psnr"][0]) if state.history.get("psnr") else None,
                final_psnr_db=float(state.history["psnr"][-1]) if state.history.get("psnr") else None,
                final_loss=float(state.history["loss"][-1]) if state.history.get("loss") else None,
                refined_psnr_db=float(state.metadata["refined_psnr"]) if "refined_psnr" in state.metadata else None,
                refined_loss=float(state.metadata["refined_loss"]) if "refined_loss" in state.metadata else None,
            )

            row = {
                "sample_index": int(sample_index),
                "label_name": label_name,
                "prior": prior_name,
                "init_psnr_db": float(state.history["psnr"][0]) if state.history.get("psnr") else None,
                "final_psnr_db": float(state.history["psnr"][-1]) if state.history.get("psnr") else None,
                "refined_psnr_db": float(state.metadata["refined_psnr"]) if "refined_psnr" in state.metadata else None,
                "final_loss": float(state.history["loss"][-1]) if state.history.get("loss") else None,
                "refined_loss": float(state.metadata["refined_loss"]) if "refined_loss" in state.metadata else None,
                "history_length": len(state.history.get("iter", [])),
                "artifacts": {
                    "history_csv": history_csv.as_posix(),
                    "history_plot": history_plot.as_posix() if history_plot is not None else None,
                    "reconstruction_plot": recon_plot.as_posix() if recon_plot is not None else None,
                },
            }
            sample_rows.append(row)
            per_run_rows.append({key: value for key, value in row.items() if key != "artifacts"})

        sample_rows.sort(
            key=lambda row: (
                -float(row["refined_psnr_db"]) if row["refined_psnr_db"] is not None else -float(row["final_psnr_db"]) if row["final_psnr_db"] is not None else float("inf"),
                float(row["refined_loss"]) if row["refined_loss"] is not None else float(row["final_loss"]) if row["final_loss"] is not None else float("inf"),
            )
        )
        sample_reports.append(
            {
                "sample_index": int(sample_index),
                "label_name": label_name,
                "results": sample_rows,
            }
        )

    grouped: dict[str, list[dict[str, object]]] = {}
    for row in per_run_rows:
        grouped.setdefault(str(row["prior"]), []).append(row)

    summary_rows = []
    for prior_name, rows in grouped.items():
        summary_rows.append(
            {
                "prior": prior_name,
                "mean_init_psnr_db": float(mean(float(row["init_psnr_db"]) for row in rows if row["init_psnr_db"] is not None)),
                "mean_final_psnr_db": float(mean(float(row["final_psnr_db"]) for row in rows if row["final_psnr_db"] is not None)),
                "mean_refined_psnr_db": float(mean(float(row["refined_psnr_db"]) for row in rows if row["refined_psnr_db"] is not None)),
                "mean_final_loss": float(mean(float(row["final_loss"]) for row in rows if row["final_loss"] is not None)),
                "mean_refined_loss": float(mean(float(row["refined_loss"]) for row in rows if row["refined_loss"] is not None)),
                "num_samples": len(rows),
            }
        )
    summary_rows.sort(key=lambda row: (-float(row["mean_refined_psnr_db"]), float(row["mean_refined_loss"])))

    report = {
        "config": {
            **asdict(
                CDPConfig(
                    init=args.init,
                    solver=args.solver,
                    likelihood=args.likelihood,
                    refiner=args.refiner,
                    image_size=args.image_size,
                    num_masks=args.num_masks,
                    max_iters=args.max_iters,
                    step_size=args.step_size,
                    admm_rho=args.admm_rho,
                    prior_strength=args.prior_strength,
                    prior_every=args.prior_every,
                    prior_domain=args.prior_domain,
                    tv_iters=args.tv_iters,
                    deep_prior_pretrained=args.deep_prior_pretrained,
                    diffusion_backbone=args.diffusion_backbone,
                    latent_backbone=args.latent_backbone,
                    latent_dim=args.latent_dim,
                    latent_mid_dim=args.latent_mid_dim,
                    latent_steps=args.latent_steps,
                    latent_lr=args.latent_lr,
                    latent_model_path=args.latent_model_path,
                    init_power_iters=args.init_power_iters,
                    init_project=args.init_project,
                    init_truncated_p=args.init_truncated_p,
                    init_truncated_kernel_size=args.init_truncated_kernel_size,
                    init_truncated_sigma=args.init_truncated_sigma,
                    init_null_frac=args.init_null_frac,
                    init_orthogonal_frac=args.init_orthogonal_frac,
                    huber_delta=args.huber_delta,
                    poisson_eps=args.poisson_eps,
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
                    legacy_options={"raar_beta": float(args.raar_beta)},
                    refiner_steps=args.refiner_steps,
                    refiner_step_size=args.refiner_step_size,
                    refiner_noise_std=args.refiner_noise_std,
                    consensus_weight_z=args.consensus_weight_z,
                    consensus_weight_field=args.consensus_weight_field,
                )
            ),
            "priors": list(args.priors),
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
