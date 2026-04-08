from __future__ import annotations

import argparse
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt
import torch

from main_review import (
    METHODS,
    REVIEW_DATASET_NAME,
    ReviewCodedDiffractionPhysics,
    UPDATES,
    _apply_review_defaults,
    _build_initial_guess,
    _display_phase_image,
    _load_method_overrides,
    _method_cfg_from_args,
    _prepare_masks,
    _resolve_run_cfg,
    _sync_init_args_from_debug_init_config,
    reconstruct_with_history,
)
from utils import get_dataset, get_dtypes, global_phase_psnr


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Debug one reconstruction method on one STL10 image.")
    parser.add_argument("--method", type=str, default="raf", choices=sorted(METHODS.keys()))
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--snap-y1", type=int, default=None)
    parser.add_argument("--snr-db", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--precision", type=int, default=None, choices=[32, 64])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--method-overrides-json", type=str, default=None)
    parser.add_argument("--sync-init-from-debug-init", action=argparse.BooleanOptionalAction, default=None, dest="sync_init_from_debug_init")
    parser.add_argument("--debug-init-config-json", type=str, default=None, dest="debug_init_config_json")
    parser.add_argument("--debug-init-results-dir", type=str, default=None, dest="debug_init_results_dir")
    parser.add_argument("--update-rule", type=str, default=None, choices=sorted(UPDATES.keys()))
    parser.add_argument("--x-init", type=str, default="truncated_spectral",choices=["spectral", "truncated_spectral", "alternating_projection", "taf_warm", "taf_ones_warm", "truncated_spectral_taf_warm", "ones", "random_unit"],)
    parser.add_argument("--project-init", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--init-power-iters", type=int, default=None)
    parser.add_argument("--init-truncated-p", type=float, default=None)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=None)
    parser.add_argument("--init-truncated-sigma", type=float, default=None)
    parser.add_argument("--twf-alpha-h", type=float, default=None)
    parser.add_argument("--twf-z-lb", type=float, default=None)
    parser.add_argument("--twf-z-ub", type=float, default=None)
    parser.add_argument("--median-twf-alpha", type=float, default=None)
    parser.add_argument("--taf-alpha", type=float, default=None)
    parser.add_argument("--raf-beta", type=float, default=None)
    parser.add_argument("--raf-use-mask", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--rwf-eps", type=float, default=None)
    parser.add_argument("--itwf-alpha", type=float, default=None)
    parser.add_argument("--itwf-keep-prob", type=float, default=None)
    parser.add_argument("--prime-beta", type=float, default=None)
    parser.add_argument("--prime-eps", type=float, default=None)
    return parser


def _fill_missing_review_defaults(args: argparse.Namespace) -> argparse.Namespace:
    base = argparse.Namespace()
    _apply_review_defaults(base)
    for key, value in vars(base).items():
        if not hasattr(args, key) or getattr(args, key) is None:
            setattr(args, key, value)
    args.methods = [str(args.method)]
    return args


def _capture_cli_overrides(args: argparse.Namespace) -> dict[str, object]:
    names = [
        "n", "snap_y1", "snr_db", "seed", "precision", "batch_size", "data_dir", "method_overrides_json",
        "sync_init_from_debug_init", "debug_init_config_json", "debug_init_results_dir", "update_rule", "x_init",
        "project_init", "iters", "lr", "init_power_iters", "init_truncated_p", "init_truncated_kernel_size",
        "init_truncated_sigma", "twf_alpha_h", "twf_z_lb", "twf_z_ub", "median_twf_alpha", "taf_alpha",
        "raf_beta", "raf_use_mask", "rwf_eps", "itwf_alpha", "itwf_keep_prob", "prime_beta", "prime_eps",
    ]
    return {name: getattr(args, name) for name in names if hasattr(args, name) and getattr(args, name) is not None}


@torch.no_grad()
def _load_stl10_example(data_dir: str, n: int, split: str, sample_index: int, batch_size: int, cdtype) -> tuple[torch.Tensor, str]:
    _, _, _, class_names, dst_train, _, testloader, trainloader, _ = get_dataset(
        dataset=REVIEW_DATASET_NAME, data_path=data_dir, batch_size=batch_size, im_size=(n, n),
        validation_size=0.1, complexify=True, force_gray=True, phase_mode="signed_pi",
    )
    if split == "train":
        dataset = trainloader.dataset if trainloader is not None else dst_train
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=True)
    else:
        loader = testloader

    seen = 0
    for images, labels in loader:
        batch_count = images.shape[0]
        if seen + batch_count <= sample_index:
            seen += batch_count
            continue
        local_index = sample_index - seen
        x = images[local_index].to(dtype=cdtype)
        x = x[0] if x.ndim == 3 and x.shape[0] == 1 else x.mean(dim=0) if x.ndim == 3 else x
        return x.reshape(1, n * n), class_names[int(labels[local_index])]

    raise ValueError(f"sample_index={sample_index} is out of range for STL10 {split} split.")


def _plot_curves(history: dict[str, list[float]], method_name: str):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    axes[0].plot(history["iter"], history["psnr"], linewidth=1.8)
    axes[0].set_title(f"{method_name} Acc / PSNR")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["iter"], [max(float(v), 1e-12) for v in history["loss"]], linewidth=1.8)
    axes[1].set_title(f"{method_name} Loss")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Loss")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()


def _plot_result(x_true: torch.Tensor, x_init: torch.Tensor, x_rec: torch.Tensor, init_psnr_db: float, rec_psnr_db: float, n: int, label_name: str, method_name: str, run_cfg):
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2))
    axes[0].imshow(_display_phase_image(x_true, n), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[0].set_title(f"GT\n{label_name}")
    axes[1].imshow(_display_phase_image(x_init, n), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[1].set_title(f"Init\nPSNR={init_psnr_db:.2f} dB")
    axes[2].imshow(_display_phase_image(x_rec, n), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[2].set_title(f"Recon\nPSNR={rec_psnr_db:.2f} dB")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{method_name} | update={run_cfg.update_rule} | init={run_cfg.init_name} | iters={run_cfg.iters} | lr={run_cfg.lr:.3e}", fontsize=12)
    fig.tight_layout()


@torch.no_grad()
def main(args: argparse.Namespace):
    cli_overrides = _capture_cli_overrides(args)
    _fill_missing_review_defaults(args)
    _sync_init_args_from_debug_init_config(args)
    for key, value in cli_overrides.items():
        setattr(args, key, value)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype, cdtype = get_dtypes(args.precision)
    x_true, label_name = _load_stl10_example(args.data_dir, args.n, args.split, args.sample_index, args.batch_size, cdtype)
    x_true = x_true.to(device=device, dtype=cdtype)

    c1 = _prepare_masks(args, dtype, cdtype, device)
    physics = ReviewCodedDiffractionPhysics(c1_imgs=c1, dtype=dtype, cdtype=cdtype, device=device, normalize_operator=args.normalize_operator)
    method_overrides_path, overrides = _load_method_overrides(args.method_overrides_json)
    run_cfg = _resolve_run_cfg(args.method, _method_cfg_from_args(args), overrides, args)
    if "iters" in cli_overrides:
        run_cfg.iters = int(args.iters)
    if "lr" in cli_overrides:
        run_cfg.lr = float(args.lr)
    if "update_rule" in cli_overrides:
        run_cfg.update_rule = str(args.update_rule)
    if "x_init" in cli_overrides:
        run_cfg.init_name = str(args.x_init)
    if "project_init" in cli_overrides:
        run_cfg.project_init = bool(args.project_init)
    if "init_power_iters" in cli_overrides:
        run_cfg.init_power_iters = int(args.init_power_iters)
    y = physics.measure(x_true, snr_db=args.snr_db)
    x_init = _build_initial_guess(
        y=y, physics=physics, init_name=str(run_cfg.init_name), seed=args.seed, dtype=dtype, cdtype=cdtype,
        project_init=bool(run_cfg.project_init), cfg=run_cfg.method_cfg, update_rule=str(run_cfg.update_rule), init_power_iters=int(run_cfg.init_power_iters),
    )
    x_rec, history = reconstruct_with_history(
        y=y, x_true=x_true.reshape(1, -1), physics=physics, method_name=args.method, run_cfg=run_cfg, seed=args.seed, dtype=dtype, cdtype=cdtype,
    )
    init_psnr_db, x_init_aligned, _ = global_phase_psnr(xh=x_init, xt=x_true.reshape(1, -1), reduce="mean", return_aligned=True, return_error=True)
    rec_psnr_db, x_rec_aligned, _ = global_phase_psnr(xh=x_rec, xt=x_true.reshape(1, -1), reduce="mean", return_aligned=True, return_error=True)

    print(
        f"Method={args.method} | split={args.split} | sample={args.sample_index} | label={label_name} | "
        f"update={run_cfg.update_rule} | init={run_cfg.init_name} | iters={run_cfg.iters} | lr={run_cfg.lr:.3e}"
    )
    print(f"Method overrides JSON: {method_overrides_path.as_posix()}" if method_overrides_path is not None else "Method overrides JSON: None")
    print(f"Init PSNR={float(init_psnr_db):.4f} dB | Final PSNR={float(history['psnr'][-1]):.4f} dB | Best PSNR={max(float(v) for v in history['psnr']):.4f} dB")

    _plot_curves(history, args.method)
    _plot_result(x_true.reshape(1, -1), x_init_aligned, x_rec_aligned, float(init_psnr_db), float(rec_psnr_db), args.n, label_name, args.method, run_cfg)
    plt.show()


if __name__ == "__main__":
    main(build_argparser().parse_args())
