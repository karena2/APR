from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import math
from dataclasses import dataclass

from torch.utils.data import DataLoader

import matplotlib.pyplot as plt
import torch

from main_review import (
    METHODS,
    REVIEW_DATASET_NAME,
    ReviewCodedDiffractionPhysics,
    UPDATES,
    _apply_review_defaults,
    _apply_stabilized_step,
    _build_initial_guess,
    _display_phase_image,
    _load_method_overrides,
    _loss_from_obs,
    _method_cfg_from_args,
    _prepare_masks,
    _resolve_run_cfg,
    _sync_init_args_from_debug_init_config,
)
from utils import get_dataset, get_dtypes, global_phase_psnr


def _ensure_local_deepinv_importable() -> None:
    if getattr(_ensure_local_deepinv_importable, "_patched", False):
        return
    try:
        importlib_metadata.metadata("deepinv")
        return
    except importlib_metadata.PackageNotFoundError:
        original_metadata = importlib_metadata.metadata

        def _patched_metadata(name: str):
            if name == "deepinv":
                return {
                    "Name": "deepinv",
                    "Summary": "Vendored deepinv package",
                    "Version": "0.0-local",
                    "Author": "local",
                    "Project-URL": "https://github.com/deepinv/deepinv",
                    "License": "BSD-3-Clause",
                }
            return original_metadata(name)

        importlib_metadata.metadata = _patched_metadata
        _ensure_local_deepinv_importable._patched = True


def _import_deepinv_prior_symbols():
    _ensure_local_deepinv_importable()
    last_exc = None
    for _ in range(2):
        try:
            from deepinv.optim.prior import TVPrior, WaveletDenoiser

            return TVPrior, WaveletDenoiser
        except Exception as exc:  # pragma: no cover
            last_exc = exc
    if last_exc is None:  # pragma: no cover
        raise RuntimeError("Unknown error importing deepinv prior symbols.")
    raise last_exc


def _import_deepinv_model_symbols():
    _ensure_local_deepinv_importable()
    last_exc = None
    for _ in range(2):
        try:
            from deepinv.models.bm3d import BM3D
            from deepinv.models.dncnn import DnCNN
            from deepinv.models.drunet import DRUNet

            return BM3D, DnCNN, DRUNet
        except Exception as exc:  # pragma: no cover
            last_exc = exc
    if last_exc is None:  # pragma: no cover
        raise RuntimeError("Unknown error importing deepinv model symbols.")
    raise last_exc


@dataclass
class PriorAdapter:
    name: str
    domain: str
    operator: object
    strength: float

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        rep = _complex_to_prior_representation(x, self.domain)
        if self.name == "waveletdenoiser":
            rep_out = self.operator(rep, ths=self.strength)
        elif self.name == "tvdenoiser":
            rep_out = self.operator(rep, ths=self.strength)
        elif self.name in {"bm3d", "dncnn", "drunet"}:
            rep_scaled = _scale_prior_representation_for_learned_denoiser(rep)
            rep_out = _unscale_prior_representation_from_learned_denoiser(
                self.operator(rep_scaled, sigma=self.strength),
                rep,
            )
        else:
            raise ValueError(f"Unsupported prior: {self.name}")
        return _prior_representation_to_complex(rep_out, self.domain, x.dtype)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Debug one reconstruction method on one STL10 image with a modular denoising prior.")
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
    parser.add_argument("--x-init", type=str, default="truncated_spectral", choices=["truncated_spectral", "alternating_projection"])
    parser.add_argument("--project-init", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--init-power-iters", type=int, default=None)
    parser.add_argument("--init-truncated-p", type=float, default=None)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=None)
    parser.add_argument("--init-truncated-sigma", type=float, default=None)
    parser.add_argument("--taf-alpha", type=float, default=None)
    parser.add_argument("--raf-beta", type=float, default=None)
    parser.add_argument("--raf-use-mask", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--rwf-eps", type=float, default=None)
    parser.add_argument("--prior-name", type=str, default="bm3d", choices=["waveletdenoiser", "tvdenoiser", "bm3d", "dncnn", "drunet"])
    parser.add_argument("--prior-domain", type=str, default="cossin", choices=["phase", "cossin"])
    parser.add_argument("--prior-strength", type=float, default=0.5) # default 0.025)
    parser.add_argument("--prior-every", type=int, default=1)
    parser.add_argument("--tv-iters", type=int, default=100)
    parser.add_argument("--wavelet-level", type=int, default=2)
    parser.add_argument("--wavelet-name", type=str, default="db8")
    parser.add_argument("--wavelet-nonlinearity", type=str, default="soft", choices=["soft", "hard", "topk"])
    parser.add_argument("--deep-prior-pretrained", type=str, default="none")
    parser.add_argument("--dncnn-depth", type=int, default=20)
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
        "init_truncated_sigma", "taf_alpha", "raf_beta", "raf_use_mask", "rwf_eps",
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


def _complex_to_prior_representation(x: torch.Tensor, domain: str) -> torch.Tensor:
    side = int(round(math.sqrt(x.shape[1])))
    x_img = x.reshape(x.shape[0], side, side)
    if domain == "phase":
        return torch.angle(x_img).unsqueeze(1).to(dtype=x.real.dtype)
    if domain == "cossin":
        phase = torch.angle(x_img)
        return torch.stack((torch.cos(phase), torch.sin(phase)), dim=1).to(dtype=x.real.dtype)
    raise ValueError(f"Unsupported prior domain: {domain}")


def _prior_representation_to_complex(rep: torch.Tensor, domain: str, cdtype: torch.dtype) -> torch.Tensor:
    if domain == "phase":
        phase = ((rep[:, 0] + torch.pi) % (2.0 * torch.pi)) - torch.pi
        return torch.exp(1j * phase.to(cdtype)).reshape(rep.shape[0], -1)
    if domain == "cossin":
        norm = torch.linalg.vector_norm(rep, dim=1, keepdim=True).clamp_min(1e-8)
        rep = rep / norm
        return torch.complex(rep[:, 0], rep[:, 1]).to(cdtype).reshape(rep.shape[0], -1)
    raise ValueError(f"Unsupported prior domain: {domain}")


def _scale_prior_representation_for_learned_denoiser(rep: torch.Tensor) -> torch.Tensor:
    rep_min = rep.amin(dim=(-2, -1), keepdim=True)
    rep_max = rep.amax(dim=(-2, -1), keepdim=True)
    dynamic = (rep_max - rep_min).clamp_min(1e-8)
    return (rep - rep_min) / dynamic


def _unscale_prior_representation_from_learned_denoiser(rep_scaled: torch.Tensor, rep_reference: torch.Tensor) -> torch.Tensor:
    ref_min = rep_reference.amin(dim=(-2, -1), keepdim=True)
    ref_max = rep_reference.amax(dim=(-2, -1), keepdim=True)
    dynamic = (ref_max - ref_min).clamp_min(1e-8)
    return rep_scaled * dynamic + ref_min


def _resolve_deep_prior_pretrained(args: argparse.Namespace, channels: int) -> str | None:
    value = str(args.deep_prior_pretrained).strip()
    if value.lower() in {"", "none", "null"}:
        return None
    if value == "download" and channels not in {1, 3}:
        raise ValueError(
            f"pretrained='download' is only valid for 1 or 3 channels in DnCNN/DRUNet, but prior-domain='{args.prior_domain}' produces {channels} channels."
        )
    return value


def _build_prior(args: argparse.Namespace, device: torch.device) -> PriorAdapter:
    TVPrior, WaveletDenoiser = _import_deepinv_prior_symbols()
    BM3D, DnCNN, DRUNet = _import_deepinv_model_symbols()
    channels = 1 if str(args.prior_domain) == "phase" else 2
    if args.prior_name == "waveletdenoiser":
        operator = WaveletDenoiser(
            level=int(args.wavelet_level),
            wv=str(args.wavelet_name),
            non_linearity=str(args.wavelet_nonlinearity),
            device=device,
            is_complex=False,
        ).to(device)
        return PriorAdapter(name="waveletdenoiser", domain=str(args.prior_domain), operator=operator, strength=float(args.prior_strength))

    if args.prior_name == "tvdenoiser":
        operator = TVPrior(n_it_max=int(args.tv_iters)).TVModel.to(device)
        return PriorAdapter(name="tvdenoiser", domain=str(args.prior_domain), operator=operator, strength=float(args.prior_strength))

    if args.prior_name == "bm3d":
        operator = BM3D().to(device)
        return PriorAdapter(name="bm3d", domain=str(args.prior_domain), operator=operator, strength=float(args.prior_strength))

    pretrained = _resolve_deep_prior_pretrained(args, channels)

    if args.prior_name == "dncnn":
        operator = DnCNN(
            in_channels=channels,
            out_channels=channels,
            depth=int(args.dncnn_depth),
            pretrained=pretrained,
            device=device,
        ).to(device)
        return PriorAdapter(name="dncnn", domain=str(args.prior_domain), operator=operator, strength=float(args.prior_strength))

    if args.prior_name == "drunet":
        operator = DRUNet(
            in_channels=channels,
            out_channels=channels,
            pretrained=pretrained,
            device=device,
        ).to(device)
        return PriorAdapter(name="drunet", domain=str(args.prior_domain), operator=operator, strength=float(args.prior_strength))

    raise ValueError(f"Unknown prior: {args.prior_name}")


@torch.no_grad()
def reconstruct_with_prior_history(
    y: torch.Tensor,
    x_true: torch.Tensor,
    physics: ReviewCodedDiffractionPhysics,
    method_name: str,
    run_cfg,
    prior: PriorAdapter,
    prior_every: int,
    seed: int,
    dtype,
    cdtype,
):
    method_fn = METHODS[method_name]
    update_fn = UPDATES[str(run_cfg.update_rule)]
    cfg = run_cfg.method_cfg
    x = _build_initial_guess(
        y, physics, str(run_cfg.init_name), seed, dtype, cdtype,
        bool(run_cfg.project_init), cfg, str(run_cfg.update_rule), int(run_cfg.init_power_iters),
    )
    rng = torch.Generator(device=y.device) if y.device.type == "cuda" else torch.Generator()
    rng.manual_seed(seed)
    state: dict[str, torch.Tensor] = {}
    obs = physics.observe(x, y, cfg["eps"])
    history = {
        "iter": [0.0],
        "loss": [_loss_from_obs(obs)],
        "psnr": [float(global_phase_psnr(x, x_true, reduce="mean"))],
    }

    for step in range(1, int(run_cfg.iters) + 1):
        grad, state = method_fn(obs, physics, state, cfg, rng)
        x_data, _ = _apply_stabilized_step(
            x=x,
            obs=obs,
            y=y,
            physics=physics,
            method_name=method_name,
            grad=grad,
            update_fn=update_fn,
            run_cfg=run_cfg,
        )
        if prior_every > 0 and step % prior_every == 0:
            x = prior.apply(x_data)
        else:
            x = x_data
        obs = physics.observe(x, y, cfg["eps"])
        history["iter"].append(float(step))
        history["loss"].append(_loss_from_obs(obs))
        history["psnr"].append(float(global_phase_psnr(x, x_true, reduce="mean")))

    return x, history


def _plot_curves(history: dict[str, list[float]], method_name: str, prior_label: str):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    axes[0].plot(history["iter"], history["psnr"], linewidth=1.8)
    axes[0].set_title(f"{method_name} + {prior_label} PSNR")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["iter"], [max(float(v), 1e-12) for v in history["loss"]], linewidth=1.8)
    axes[1].set_title(f"{method_name} + {prior_label} Loss")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Loss")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()


def _plot_result(x_true: torch.Tensor, x_init: torch.Tensor, x_rec: torch.Tensor, init_psnr_db: float, rec_psnr_db: float, n: int, label_name: str, method_name: str, run_cfg, prior: PriorAdapter, prior_every: int):
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2))
    axes[0].imshow(_display_phase_image(x_true, n), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[0].set_title(f"GT\n{label_name}")
    axes[1].imshow(_display_phase_image(x_init, n), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[1].set_title(f"Init\nPSNR={init_psnr_db:.2f} dB")
    axes[2].imshow(_display_phase_image(x_rec, n), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[2].set_title(f"Recon\nPSNR={rec_psnr_db:.2f} dB")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(
        f"{method_name} | prior={prior.name}:{prior.domain} | strength={prior.strength:.3e} | "
        f"every={prior_every} | update={run_cfg.update_rule} | init={run_cfg.init_name}",
        fontsize=12,
    )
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

    prior = _build_prior(args, device)
    y = physics.measure(x_true, snr_db=args.snr_db)
    x_init = _build_initial_guess(
        y=y, physics=physics, init_name=str(run_cfg.init_name), seed=args.seed, dtype=dtype, cdtype=cdtype,
        project_init=bool(run_cfg.project_init), cfg=run_cfg.method_cfg, update_rule=str(run_cfg.update_rule), init_power_iters=int(run_cfg.init_power_iters),
    )
    x_rec, history = reconstruct_with_prior_history(
        y=y,
        x_true=x_true.reshape(1, -1),
        physics=physics,
        method_name=args.method,
        run_cfg=run_cfg,
        prior=prior,
        prior_every=max(1, int(args.prior_every)),
        seed=args.seed,
        dtype=dtype,
        cdtype=cdtype,
    )

    init_psnr_db, x_init_aligned, _ = global_phase_psnr(xh=x_init, xt=x_true.reshape(1, -1), reduce="mean", return_aligned=True, return_error=True)
    rec_psnr_db, x_rec_aligned, _ = global_phase_psnr(xh=x_rec, xt=x_true.reshape(1, -1), reduce="mean", return_aligned=True, return_error=True)

    print(
        f"Method={args.method} | prior={prior.name} | domain={prior.domain} | strength={prior.strength:.3e} | "
        f"every={max(1, int(args.prior_every))} | split={args.split} | sample={args.sample_index} | label={label_name}"
    )
    print(
        f"update={run_cfg.update_rule} | init={run_cfg.init_name} | iters={run_cfg.iters} | "
        f"lr={run_cfg.lr:.3e} | tv_iters={int(args.tv_iters)}"
    )
    print(f"Method overrides JSON: {method_overrides_path.as_posix()}" if method_overrides_path is not None else "Method overrides JSON: None")
    print(f"Init PSNR={float(init_psnr_db):.4f} dB | Final PSNR={float(history['psnr'][-1]):.4f} dB | Best PSNR={max(float(v) for v in history['psnr']):.4f} dB")

    _plot_curves(history, args.method, f"{prior.name}:{prior.domain}")
    _plot_result(
        x_true.reshape(1, -1),
        x_init_aligned,
        x_rec_aligned,
        float(init_psnr_db),
        float(rec_psnr_db),
        args.n,
        label_name,
        args.method,
        run_cfg,
        prior,
        max(1, int(args.prior_every)),
    )
    plt.show()


if __name__ == "__main__":
    main(build_argparser().parse_args())
