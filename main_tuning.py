from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import warnings

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from utils import (
    add_awgn_from_snr,
    collect_phase_only_from_loader,
    dct2_lowfreq_basis,
    fft2c,
    fisher_update_c1_dataset,
    gen_random_gaussian_masks,
    gen_mask_from_basis,
    global_phase_psnr,
    get_dataset,
    get_dtypes,
    ifft2c,
    wrap_to_pi,
)


METHOD_PRETTY_NAMES = {
    "wf": "WF",
    "twf": "TWF",
    "median-twf": "Median-TWF",
    "taf": "TAF",
    "raf": "RAF",
    "rwf": "RWF",
    "itwf": "ITWF",
    "prime": "PRIME",
}

INIT_PRETTY_NAMES = {
    "none": "No Init (Zero Phase)",
    "standard_spectral": "Standard Spectral",
    "truncated_spectral": "Truncated Spectral",
    "weighted_spectral": "Weighted Spectral",
    "opi": "Orthogonality-Promoting",
    "null": "Null",
    "truncated_power": "Truncated Power",
    "phaselift_warm": "PhaseLift Warm (Surrogate)",
    "phasemax_warm": "PhaseMax Warm",
    "alternating_projection": "Alternating Projection",
    "amp": "AMP Warm",
    "learned": "Learned Warm (Surrogate)",
}

INIT_SURROGATE_NOTES = {
    "phaselift_warm": "Uses truncated spectral surrogate instead of SDP PhaseLift (intractable for n=96).",
    "learned": "Uses weighted spectral surrogate because no trained initialization network is provided.",
}


class Y1FourierSensing:
    """y1-only Fourier sensing model with multiple phase masks."""

    def __init__(self, c1_imgs: torch.Tensor, dtype, cdtype, device: torch.device):
        self.c1_imgs = c1_imgs.to(device=device, dtype=dtype)
        self.dtype = dtype
        self.cdtype = cdtype
        self.device = device
        self.s1, self.n, _ = self.c1_imgs.shape
        self.scale = 1.0 / math.sqrt(self.s1)
        self.phase = torch.exp(1j * self.c1_imgs.to(cdtype)).unsqueeze(0)
        self.phase_conj = self.phase.conj()
        self.linear_physics = None
        self.physics = None

        try:
            import deepinv as dinv

            def _B(x: torch.Tensor, **kwargs) -> torch.Tensor:
                del kwargs
                return self.scale * fft2c(x.to(self.cdtype) * self.phase)

            def _B_adjoint(y: torch.Tensor, **kwargs) -> torch.Tensor:
                del kwargs
                tmp = ifft2c(y.to(self.cdtype))
                return self.scale * (self.phase_conj * tmp).sum(dim=1, keepdim=True)

            self.linear_physics = dinv.physics.LinearPhysics(
                A=_B,
                A_adjoint=_B_adjoint,
                img_size=(1, self.n, self.n),
            )
            self.physics = dinv.physics.PhaseRetrieval(self.linear_physics)
        except Exception as exc:  # pragma: no cover
            warnings.warn(
                f"DeepInverse could not be initialized ({exc}). Falling back to legacy sensing ops.",
                RuntimeWarning,
            )

    def _reshape_signal(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], 1, self.n, self.n).to(device=self.device, dtype=self.cdtype)

    def field(self, x: torch.Tensor) -> torch.Tensor:
        x_img = self._reshape_signal(x)
        if self.linear_physics is not None:
            return self.linear_physics.A(x_img)
        return self.scale * fft2c(x_img * self.phase)

    def field_adjoint(self, z: torch.Tensor) -> torch.Tensor:
        bsz = z.shape[0]
        if self.linear_physics is not None:
            x_adj = self.linear_physics.A_adjoint(z.to(self.cdtype))
            return x_adj.reshape(bsz, -1)
        tmp = ifft2c(z.to(self.cdtype))
        return (self.scale * (self.phase_conj * tmp).sum(dim=1)).reshape(bsz, -1)

    def intensity_vjp(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        x_img = self._reshape_signal(x)
        if self.physics is not None:
            grad = self.physics.A_vjp(x_img, v.to(device=self.device, dtype=self.dtype))
            return grad.reshape(x.shape[0], -1)
        return 2.0 * self.field_adjoint(self.field(x) * v.to(self.cdtype))

    def spectral_init(self, y1: torch.Tensor, n_iter: int) -> Optional[torch.Tensor]:
        if self.physics is None:
            return None
        x0 = self.physics.A_dagger(y1.to(device=self.device, dtype=self.dtype), n_iter=n_iter)
        return x0.reshape(y1.shape[0], -1).to(device=self.device, dtype=self.cdtype)

    def forward_field(self, x: torch.Tensor) -> torch.Tensor:
        return self.field(x)

    def measure(self, x: torch.Tensor, snr_db: float | None = None) -> torch.Tensor:
        x_img = self._reshape_signal(x)
        if self.physics is not None:
            y1 = self.physics.A(x_img).to(self.dtype)
        else:
            y1 = self.field(x).abs().square().to(self.dtype)
        return add_awgn_from_snr(y1, snr_db)

    def backproject(self, z: torch.Tensor) -> torch.Tensor:
        return self.field_adjoint(z)

    def observation(self, x: torch.Tensor, y1: torch.Tensor, eps: float = 1e-8) -> Dict[str, torch.Tensor]:
        u = self.field(x)
        abs_u = u.abs()
        residual_int = (abs_u ** 2) - y1
        sqrt_y = torch.sqrt(y1.clamp_min(0.0) + eps)
        residual_amp = abs_u - sqrt_y
        direction = u / (abs_u + eps)
        return {
            "x": x,
            "u": u,
            "abs_u": abs_u,
            "residual_int": residual_int,
            "residual_amp": residual_amp,
            "sqrt_y": sqrt_y,
            "direction": direction,
        }


MethodFn = Callable[
    [Dict[str, torch.Tensor], Y1FourierSensing, Dict[str, torch.Tensor], Dict[str, float], Optional[torch.Generator]],
    Tuple[torch.Tensor, Dict[str, torch.Tensor]],
]
InitFn = Callable[[torch.Tensor, Y1FourierSensing, Dict[str, float], int], Optional[torch.Tensor]]


def _batch_mean_threshold(values: torch.Tensor, alpha: float) -> torch.Tensor:
    return alpha * values.mean(dim=(1, 2, 3), keepdim=True)


def _batch_median_threshold(values: torch.Tensor, alpha: float) -> torch.Tensor:
    med = values.reshape(values.shape[0], -1).median(dim=1).values
    return alpha * med.view(-1, 1, 1, 1)


def wf_gradient(
    obs: Dict[str, torch.Tensor],
    sensing: Y1FourierSensing,
    state: Dict[str, torch.Tensor],
    cfg: Dict[str, float],
    generator: torch.Generator | None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    del cfg, generator
    grad = 0.5 * sensing.intensity_vjp(obs["x"], obs["residual_int"])
    return grad, state


def twf_gradient(
    obs: Dict[str, torch.Tensor],
    sensing: Y1FourierSensing,
    state: Dict[str, torch.Tensor],
    cfg: Dict[str, float],
    generator: torch.Generator | None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    del generator
    abs_r = obs["residual_int"].abs()
    tau = _batch_mean_threshold(abs_r, cfg["twf_alpha"])
    mask = (abs_r <= tau).to(obs["residual_int"].dtype)
    grad = 0.5 * sensing.intensity_vjp(obs["x"], mask * obs["residual_int"])
    return grad, state


def median_twf_gradient(
    obs: Dict[str, torch.Tensor],
    sensing: Y1FourierSensing,
    state: Dict[str, torch.Tensor],
    cfg: Dict[str, float],
    generator: torch.Generator | None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    del generator
    abs_r = obs["residual_int"].abs()
    tau = _batch_median_threshold(abs_r, cfg["median_twf_alpha"])
    mask = (abs_r <= tau).to(obs["residual_int"].dtype)
    grad = 0.5 * sensing.intensity_vjp(obs["x"], mask * obs["residual_int"])
    return grad, state


def taf_gradient(
    obs: Dict[str, torch.Tensor],
    sensing: Y1FourierSensing,
    state: Dict[str, torch.Tensor],
    cfg: Dict[str, float],
    generator: torch.Generator | None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    del generator
    abs_u = obs["abs_u"]
    mask = (abs_u >= cfg["taf_alpha"] * obs["sqrt_y"]).to(abs_u.dtype)
    q = (mask * obs["residual_amp"]).to(sensing.cdtype) * obs["direction"]
    grad = sensing.field_adjoint(q)
    return grad, state


def raf_gradient(
    obs: Dict[str, torch.Tensor],
    sensing: Y1FourierSensing,
    state: Dict[str, torch.Tensor],
    cfg: Dict[str, float],
    generator: torch.Generator | None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    del generator
    abs_u = obs["abs_u"]
    mask = (abs_u >= cfg["taf_alpha"] * obs["sqrt_y"]).to(abs_u.dtype)
    weights = abs_u / (abs_u + cfg["raf_beta"])
    q = (mask * weights * obs["residual_amp"]).to(sensing.cdtype) * obs["direction"]
    grad = sensing.field_adjoint(q)
    return grad, state


def rwf_gradient(
    obs: Dict[str, torch.Tensor],
    sensing: Y1FourierSensing,
    state: Dict[str, torch.Tensor],
    cfg: Dict[str, float],
    generator: torch.Generator | None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    del generator
    r = obs["residual_int"]
    smooth_sign = r / torch.sqrt(r * r + cfg["rwf_eps"] ** 2)
    rho_prime = r + 0.5 * cfg["rwf_eps"] * smooth_sign
    grad = 0.5 * sensing.intensity_vjp(obs["x"], rho_prime)
    return grad, state


def itwf_gradient(
    obs: Dict[str, torch.Tensor],
    sensing: Y1FourierSensing,
    state: Dict[str, torch.Tensor],
    cfg: Dict[str, float],
    generator: torch.Generator | None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    abs_r = obs["residual_int"].abs()
    tau = _batch_mean_threshold(abs_r, cfg["itwf_alpha"])
    trunc = (abs_r <= tau).to(obs["residual_int"].dtype)

    keep_prob = cfg["itwf_keep_prob"]
    if generator is None:
        rand = torch.rand(abs_r.shape, device=abs_r.device, dtype=abs_r.dtype)
    else:
        rand = torch.rand(abs_r.shape, device=abs_r.device, dtype=abs_r.dtype, generator=generator)
    stoch = (rand < keep_prob).to(abs_r.dtype) / max(keep_prob, 1e-8)

    grad = 0.5 * sensing.intensity_vjp(obs["x"], trunc * stoch * obs["residual_int"])
    return grad, state


def prime_gradient(
    obs: Dict[str, torch.Tensor],
    sensing: Y1FourierSensing,
    state: Dict[str, torch.Tensor],
    cfg: Dict[str, float],
    generator: torch.Generator | None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    del generator
    abs_u = obs["abs_u"]
    weights = abs_u / (abs_u + cfg["prime_beta"])
    grad = 0.5 * sensing.intensity_vjp(obs["x"], weights * obs["residual_int"])

    h_scalar = (weights * (abs_u ** 2)).mean(dim=(1, 2, 3), keepdim=True).reshape(-1, 1)
    h_scalar = h_scalar.clamp_min(cfg["prime_eps"])
    grad = grad / h_scalar
    state["last_h_scalar"] = h_scalar
    return grad, state


RECON_METHODS: Dict[str, MethodFn] = {
    "wf": wf_gradient,
    "twf": twf_gradient,
    "median-twf": median_twf_gradient,
    "taf": taf_gradient,
    "raf": raf_gradient,
    "rwf": rwf_gradient,
    "itwf": itwf_gradient,
    "prime": prime_gradient,
}

METHOD_TUNING_GRIDS: Dict[str, Dict[str, List[float]]] = {
    "wf": {},
    "twf": {"twf_alpha": [1.5, 2.0, 2.5, 3.0, 4.0]},
    "median-twf": {"median_twf_alpha": [1.0, 1.5, 2.0, 2.5, 3.0]},
    "taf": {"taf_alpha": [0.05, 0.1, 0.2, 0.35, 0.5]},
    "raf": {
        "taf_alpha": [0.05, 0.1, 0.2, 0.35],
        "raf_beta": [0.1, 0.3, 0.5, 1.0, 2.0],
    },
    "rwf": {"rwf_eps": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]},
    "itwf": {
        "itwf_alpha": [1.5, 2.0, 2.5, 3.0, 4.0],
        "itwf_keep_prob": [0.1, 0.2, 0.3, 0.5, 0.8],
    },
    "prime": {
        "prime_beta": [0.05, 0.1, 0.3, 0.5, 1.0, 2.0],
        "prime_eps": [1e-4, 1e-3, 1e-2],
    },
}


def _default_method_list() -> List[str]:
    return list(RECON_METHODS.keys())


def _default_init_list() -> List[str]:
    return [
        "none",
        "standard_spectral",
        "truncated_spectral",
        "weighted_spectral",
        "opi",
        "null",
        "truncated_power",
        "phaselift_warm",
        "phasemax_warm",
        "alternating_projection",
        "amp",
        "learned",
    ]


def _merge_search_values(base_value: float, candidates: List[float]) -> List[float]:
    merged: List[float] = []
    seen = set()
    for value in [float(base_value)] + [float(v) for v in candidates]:
        key = f"{value:.12g}"
        if key in seen:
            continue
        seen.add(key)
        merged.append(value)
    return merged


def _serialize_method_cfg(method_cfg: Dict[str, float]) -> Dict[str, float]:
    return {k: float(v) for k, v in method_cfg.items()}


def _make_default_method_settings(
    method_names: List[str],
    method_cfg: Dict[str, float],
    lr: float,
    iters: int,
) -> Dict[str, Dict[str, object]]:
    settings: Dict[str, Dict[str, object]] = {}
    for method_name in method_names:
        settings[method_name] = {
            "method_cfg": dict(method_cfg),
            "lr": float(lr),
            "iters": int(iters),
        }
    return settings


def _iter_tuning_candidates(
    method_name: str,
    base_method_cfg: Dict[str, float],
    lr_candidates: List[float],
) -> List[Dict[str, object]]:
    method_space = METHOD_TUNING_GRIDS[method_name]
    param_names = list(method_space.keys())
    param_values = [
        _merge_search_values(base_method_cfg[name], method_space[name])
        for name in param_names
    ]

    candidates: List[Dict[str, object]] = []
    value_products = list(product(*param_values)) if param_values else [()]
    for lr in lr_candidates:
        for values in value_products:
            cfg = dict(base_method_cfg)
            for name, value in zip(param_names, values):
                cfg[name] = float(value)
            candidates.append({"lr": float(lr), "method_cfg": cfg})
    return candidates


def _loss_from_obs(obs: Dict[str, torch.Tensor]) -> float:
    return float((0.5 * (obs["residual_int"] ** 2).mean()).item())


def _psnr_from_x(x: torch.Tensor, x_true_flat: torch.Tensor) -> float:
    psnr_val = global_phase_psnr(x, x_true_flat, reduce="mean")
    return float(psnr_val)


def _make_generator(seed: int, device: torch.device) -> torch.Generator:
    if device.type == "cuda":
        g = torch.Generator(device=device)
    else:
        g = torch.Generator()
    g.manual_seed(seed)
    return g


def _random_unit_complex(
    bsz: int,
    n2: int,
    dtype,
    cdtype,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    phase = 2.0 * torch.pi * torch.rand((bsz, n2), dtype=dtype, device=device, generator=generator)
    return torch.exp(1j * phase.to(cdtype))


def _project_unit_modulus(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.abs() + eps)


def _euclidean_update(x: torch.Tensor, grad: torch.Tensor, lr: float, eps: float) -> torch.Tensor:
    del eps
    return x - lr * grad


def _unit_modulus_projected_update(x: torch.Tensor, grad: torch.Tensor, lr: float, eps: float) -> torch.Tensor:
    return _project_unit_modulus(x - lr * grad, eps=eps)


def _phase_tangent_update(x: torch.Tensor, grad: torch.Tensor, lr: float, eps: float) -> torch.Tensor:
    del eps
    phase = wrap_to_pi(torch.angle(x) - lr * (grad * x.conj()).imag)
    return torch.exp(1j * phase.to(x.real.dtype))


UPDATE_RULES: Dict[str, Callable[[torch.Tensor, torch.Tensor, float, float], torch.Tensor]] = {
    "euclidean": _euclidean_update,
    "unit_modulus_projected": _unit_modulus_projected_update,
    "phase_tangent": _phase_tangent_update,
}


def _normalize_batch_vectors(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / (torch.linalg.norm(x, dim=1, keepdim=True) + eps)


def _mask_by_truncation_alpha(y1: torch.Tensor, alpha: float) -> torch.Tensor:
    y_bar = y1.mean(dim=(1, 2, 3), keepdim=True)
    return (y1 <= alpha * y_bar).to(y1.dtype)


def _mask_by_small_quantile(y1: torch.Tensor, rho: float) -> torch.Tensor:
    rho = float(max(0.0, min(1.0, rho)))
    flat = y1.reshape(y1.shape[0], -1)
    q = torch.quantile(flat, q=rho, dim=1, keepdim=True)
    return (flat <= q).reshape_as(y1).to(y1.dtype)


def _hard_threshold_batch(x: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    keep_ratio = float(max(0.0, min(1.0, keep_ratio)))
    if keep_ratio >= 1.0:
        return x
    bsz, n2 = x.shape
    k = max(1, int(round(keep_ratio * n2)))
    mag = x.abs()
    thresh = torch.topk(mag, k=k, dim=1).values[:, -1].unsqueeze(1)
    return x * (mag >= thresh)


def _spectral_power_init(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    iters: int,
    seed: int,
    eps: float,
    weight: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    bsz, _, n, _ = y1.shape
    n2 = n * n
    g = _make_generator(seed, y1.device)
    x = _random_unit_complex(bsz, n2, sensing.dtype, sensing.cdtype, y1.device, g)

    coeff = y1 if weight is None else weight
    if mask is not None:
        coeff = coeff * mask.to(coeff.dtype)
    coeff_c = coeff.to(sensing.cdtype)

    for _ in range(max(1, iters)):
        u = sensing.forward_field(x)
        x = sensing.backproject(coeff_c * u)
        x = _normalize_batch_vectors(x, eps=eps)
    return x


def init_none(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    cfg: Dict[str, float],
    seed: int,
) -> Optional[torch.Tensor]:
    del y1, sensing, cfg, seed
    return None


def init_standard_spectral(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    cfg: Dict[str, float],
    seed: int,
) -> Optional[torch.Tensor]:
    x0 = sensing.spectral_init(y1, n_iter=int(cfg["init_power_iters"]))
    if x0 is not None:
        del seed
        return x0
    return _spectral_power_init(
        y1=y1,
        sensing=sensing,
        iters=int(cfg["init_power_iters"]),
        seed=seed,
        eps=cfg["init_eps"],
    )


def init_truncated_spectral(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    cfg: Dict[str, float],
    seed: int,
) -> Optional[torch.Tensor]:
    mask = _mask_by_truncation_alpha(y1, alpha=cfg["init_trunc_alpha"])
    return _spectral_power_init(
        y1=y1,
        sensing=sensing,
        iters=int(cfg["init_power_iters"]),
        seed=seed,
        eps=cfg["init_eps"],
        mask=mask,
    )


def init_weighted_spectral(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    cfg: Dict[str, float],
    seed: int,
) -> Optional[torch.Tensor]:
    weight = y1 / (y1 + cfg["init_eps"])
    return _spectral_power_init(
        y1=y1,
        sensing=sensing,
        iters=int(cfg["init_power_iters"]),
        seed=seed,
        eps=cfg["init_eps"],
        weight=weight,
    )


def init_opi(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    cfg: Dict[str, float],
    seed: int,
) -> Optional[torch.Tensor]:
    bsz, _, n, _ = y1.shape
    n2 = n * n
    g = _make_generator(seed, y1.device)
    x = _random_unit_complex(bsz, n2, sensing.dtype, sensing.cdtype, y1.device, g)
    mask = _mask_by_small_quantile(y1, rho=cfg["init_opi_rho"]).to(sensing.cdtype)

    for _ in range(max(1, int(cfg["init_power_iters"]))):
        u = sensing.forward_field(x)
        grad = sensing.backproject(mask * u)
        x = _normalize_batch_vectors(x - cfg["init_opi_step"] * grad, eps=cfg["init_eps"])
    return x


def init_null(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    cfg: Dict[str, float],
    seed: int,
) -> Optional[torch.Tensor]:
    bsz, _, n, _ = y1.shape
    n2 = n * n
    g = _make_generator(seed, y1.device)
    x = _random_unit_complex(bsz, n2, sensing.dtype, sensing.cdtype, y1.device, g)
    mask = _mask_by_small_quantile(y1, rho=cfg["init_null_rho"]).to(sensing.cdtype)

    for _ in range(max(1, int(cfg["init_power_iters"]))):
        u = sensing.forward_field(x)
        grad = sensing.backproject(mask * u)
        x = _normalize_batch_vectors(x - cfg["init_null_step"] * grad, eps=cfg["init_eps"])
    return x


def init_truncated_power(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    cfg: Dict[str, float],
    seed: int,
) -> Optional[torch.Tensor]:
    bsz, _, n, _ = y1.shape
    n2 = n * n
    g = _make_generator(seed, y1.device)
    x = _random_unit_complex(bsz, n2, sensing.dtype, sensing.cdtype, y1.device, g)
    mask = _mask_by_truncation_alpha(y1, alpha=cfg["init_trunc_alpha"])
    coeff = (mask * y1).to(sensing.cdtype)

    for _ in range(max(1, int(cfg["init_power_iters"]))):
        u = sensing.forward_field(x)
        v = sensing.backproject(coeff * u)
        v = _hard_threshold_batch(v, keep_ratio=cfg["init_tpm_keep_ratio"])
        x = _normalize_batch_vectors(v, eps=cfg["init_eps"])
    return x


def init_phaselift_warm(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    cfg: Dict[str, float],
    seed: int,
) -> Optional[torch.Tensor]:
    # SDP PhaseLift is replaced by a practical truncated spectral surrogate.
    return init_truncated_spectral(y1, sensing, cfg, seed)


def init_phasemax_warm(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    cfg: Dict[str, float],
    seed: int,
) -> Optional[torch.Tensor]:
    anchor = init_standard_spectral(y1, sensing, cfg, seed)
    assert anchor is not None
    anchor = _normalize_batch_vectors(anchor, eps=cfg["init_eps"])
    x = anchor.clone()
    bound = torch.sqrt(y1.clamp_min(0.0) + cfg["init_eps"])

    for _ in range(max(1, int(cfg["init_phasemax_iters"]))):
        u = sensing.forward_field(x)
        abs_u = u.abs()
        scale = torch.minimum(torch.ones_like(abs_u), bound / (abs_u + cfg["init_eps"]))
        u_proj = u * scale.to(sensing.cdtype)
        x_proj = sensing.backproject(u_proj)
        x = _normalize_batch_vectors(
            x_proj + cfg["init_phasemax_anchor_weight"] * anchor,
            eps=cfg["init_eps"],
        )
    return x


def init_alternating_projection(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    cfg: Dict[str, float],
    seed: int,
) -> Optional[torch.Tensor]:
    bsz, _, n, _ = y1.shape
    n2 = n * n
    g = _make_generator(seed, y1.device)
    x = _random_unit_complex(bsz, n2, sensing.dtype, sensing.cdtype, y1.device, g)
    sqrt_y = torch.sqrt(y1.clamp_min(0.0) + cfg["init_eps"]).to(sensing.cdtype)

    for _ in range(max(1, int(cfg["init_altproj_iters"]))):
        u = sensing.forward_field(x)
        u = sqrt_y * (u / (u.abs() + cfg["init_eps"]))
        x = sensing.backproject(u)
        x = _normalize_batch_vectors(x, eps=cfg["init_eps"])
    return x


def init_amp(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    cfg: Dict[str, float],
    seed: int,
) -> Optional[torch.Tensor]:
    bsz, _, n, _ = y1.shape
    n2 = n * n
    g = _make_generator(seed, y1.device)
    x = _random_unit_complex(bsz, n2, sensing.dtype, sensing.cdtype, y1.device, g)
    onsager = torch.zeros_like(y1, dtype=sensing.dtype, device=y1.device)

    for _ in range(max(1, int(cfg["init_amp_iters"]))):
        u = sensing.forward_field(x)
        resid = y1 - (u.abs() ** 2)
        p = resid + cfg["init_amp_damp"] * onsager
        grad = sensing.backproject(p.to(sensing.cdtype) * u)
        x = x + cfg["init_amp_step"] * grad
        x = torch.exp(1j * torch.angle(x))
        onsager = p
    return x


def init_learned(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    cfg: Dict[str, float],
    seed: int,
) -> Optional[torch.Tensor]:
    # No learned model checkpoint is available in this project; use weighted spectral surrogate.
    return init_weighted_spectral(y1, sensing, cfg, seed)


INIT_METHODS: Dict[str, InitFn] = {
    "none": init_none,
    "standard_spectral": init_standard_spectral,
    "truncated_spectral": init_truncated_spectral,
    "weighted_spectral": init_weighted_spectral,
    "opi": init_opi,
    "null": init_null,
    "truncated_power": init_truncated_power,
    "phaselift_warm": init_phaselift_warm,
    "phasemax_warm": init_phasemax_warm,
    "alternating_projection": init_alternating_projection,
    "amp": init_amp,
    "learned": init_learned,
}


def reconstruct_with_history(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    method_name: str,
    method_cfg: Dict[str, float],
    iters: int,
    lr: float,
    seed: int,
    update_rule: str,
    x0: torch.Tensor | None = None,
    x_true: torch.Tensor | None = None,
    show_progress: bool = False,
) -> Tuple[torch.Tensor, Dict[str, List[float]]]:
    method_fn = RECON_METHODS[method_name]
    update_fn = UPDATE_RULES[update_rule]
    bsz, _, n, _ = y1.shape
    n2 = n * n
    dtype = y1.dtype
    cdtype = sensing.cdtype
    device = y1.device

    if x0 is None:
        x = torch.ones((bsz, n2), dtype=cdtype, device=device)
    else:
        x = x0.to(device=device, dtype=cdtype).reshape(bsz, n2)
        if update_rule != "euclidean":
            x = _project_unit_modulus(x, eps=method_cfg["eps"])

    x_true_flat = None if x_true is None else x_true.reshape(bsz, n2).to(device=device, dtype=cdtype)
    rng = _make_generator(seed, device)
    state: Dict[str, torch.Tensor] = {}

    obs = sensing.observation(x, y1, eps=method_cfg["eps"])
    history = {
        "iter": [0.0],
        "loss": [_loss_from_obs(obs)],
        "psnr": [_psnr_from_x(x, x_true_flat) if x_true_flat is not None else float("nan")],
    }

    step_iter = range(1, iters + 1)
    if show_progress:
        step_iter = tqdm(step_iter, total=iters, desc=METHOD_PRETTY_NAMES[method_name], leave=False)

    for step in step_iter:
        grad, state = method_fn(obs, sensing, state, method_cfg, rng)
        x = update_fn(x, grad, lr, method_cfg["eps"]).to(dtype=cdtype)
        obs = sensing.observation(x, y1, eps=method_cfg["eps"])

        history["iter"].append(float(step))
        history["loss"].append(_loss_from_obs(obs))
        if x_true_flat is not None:
            history["psnr"].append(_psnr_from_x(x, x_true_flat))
        else:
            history["psnr"].append(float("nan"))

    return x, history


def reconstruct_phase_only(
    y1: torch.Tensor,
    sensing: Y1FourierSensing,
    method_name: str,
    method_cfg: Dict[str, float],
    iters: int,
    lr: float,
    seed: int,
    update_rule: str,
    x0: torch.Tensor | None = None,
) -> torch.Tensor:
    method_fn = RECON_METHODS[method_name]
    update_fn = UPDATE_RULES[update_rule]
    bsz, _, n, _ = y1.shape
    n2 = n * n
    dtype = y1.dtype
    cdtype = sensing.cdtype
    device = y1.device

    if x0 is None:
        x = torch.ones((bsz, n2), dtype=cdtype, device=device)
    else:
        x = x0.to(device=device, dtype=cdtype).reshape(bsz, n2)
        if update_rule != "euclidean":
            x = _project_unit_modulus(x, eps=method_cfg["eps"])

    rng = _make_generator(seed, device)
    state: Dict[str, torch.Tensor] = {}
    obs = sensing.observation(x, y1, eps=method_cfg["eps"])

    for _ in range(iters):
        grad, state = method_fn(obs, sensing, state, method_cfg, rng)
        x = update_fn(x, grad, lr, method_cfg["eps"]).to(dtype=cdtype)
        obs = sensing.observation(x, y1, eps=method_cfg["eps"])

    return x


def _plot_curves(
    curves: Dict[str, Dict[str, List[float]]],
    key: str,
    ylabel: str,
    output_path: Path,
    logy: bool = False,
    label_map: Optional[Dict[str, str]] = None,
):
    names = METHOD_PRETTY_NAMES if label_map is None else label_map
    plt.figure(figsize=(10, 6))
    for name, history in curves.items():
        plt.plot(history["iter"], history[key], label=names.get(name, name), linewidth=1.8)
    plt.xlabel("Iteration")
    plt.ylabel(ylabel)
    if logy:
        plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def _write_curves_csv(curves: Dict[str, Dict[str, List[float]]], output_dir: Path):
    for method_name, history in curves.items():
        path = output_dir / f"curve_{method_name}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["iteration", "global_phase_psnr_db", "loss"])
            for it, psnr_val, loss_val in zip(history["iter"], history["psnr"], history["loss"]):
                writer.writerow([it, psnr_val, loss_val])


def _build_summary(
    curves: Dict[str, Dict[str, List[float]]],
    method_settings: Optional[Dict[str, Dict[str, object]]] = None,
) -> List[Dict[str, float | str]]:
    rows: List[Dict[str, float | str]] = []
    for method_name, history in curves.items():
        psnr_vals = history["psnr"]
        loss_vals = history["loss"]
        best_idx = max(range(len(psnr_vals)), key=lambda i: psnr_vals[i])
        min_loss = min(loss_vals)
        settings = None if method_settings is None else method_settings.get(method_name)
        rows.append(
            {
                "method": method_name,
                "method_pretty": METHOD_PRETTY_NAMES[method_name],
                "final_psnr_db": psnr_vals[-1],
                "best_psnr_db": psnr_vals[best_idx],
                "iter_best_psnr": history["iter"][best_idx],
                "final_loss": loss_vals[-1],
                "min_loss": min_loss,
                "selected_iters": int(settings["iters"]) if settings is not None else int(history["iter"][-1]),
                "recon_lr": float(settings["lr"]) if settings is not None else float("nan"),
                "config_json": (
                    json.dumps(_serialize_method_cfg(settings["method_cfg"]), sort_keys=True)
                    if settings is not None
                    else ""
                ),
            }
        )
    rows.sort(key=lambda r: float(r["final_psnr_db"]), reverse=True)
    return rows


def _write_summary_csv(summary_rows: List[Dict[str, float | str]], output_path: Path):
    fieldnames = [
        "method",
        "method_pretty",
        "final_psnr_db",
        "best_psnr_db",
        "iter_best_psnr",
        "final_loss",
        "min_loss",
        "selected_iters",
        "recon_lr",
        "config_json",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)


def _write_report(
    output_path: Path,
    summary_rows: List[Dict[str, float | str]],
    args: argparse.Namespace,
    output_dir: Path,
    method_settings: Optional[Dict[str, Dict[str, object]]] = None,
):
    best_psnr = summary_rows[0]
    best_loss = min(summary_rows, key=lambda r: float(r["final_loss"]))

    lines = [
        "# Reconstruction Methods Benchmark",
        "",
        f"- Dataset: `{args.dataset}`",
        f"- Image size: `{args.n}x{args.n}`",
        f"- y1 snapshots: `{args.snap_y1}`",
        f"- Coded aperture design: `{args.coded_aperture_design}`",
        f"- Update rule: `{args.update_rule}`",
        (
            f"- Fisher steps: `{args.fisher_steps}`"
            if args.coded_aperture_design == "fisher"
            else "- Fisher steps: `N/A (random masks)`"
        ),
        (
            f"- Comparison policy: `validation-tuned configs per method`"
            if method_settings is not None
            else f"- Reconstruction iterations: `{args.recon_iters}`"
        ),
        f"- Curve samples: `{args.curve_samples}`",
        f"- Noise level (SNR): `{args.snr_db} dB`",
        "",
        "## Ranking by Final Global-Phase PSNR",
        "",
        "| Rank | Method | Final Global-Phase PSNR (dB) | Best Global-Phase PSNR (dB) | Iter@Best | Selected Iters | Recon LR | Final Loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(summary_rows, start=1):
        lines.append(
            f"| {idx} | {row['method_pretty']} | {float(row['final_psnr_db']):.4f} | "
            f"{float(row['best_psnr_db']):.4f} | {float(row['iter_best_psnr']):.0f} | "
            f"{int(row['selected_iters'])} | {float(row['recon_lr']):.3e} | {float(row['final_loss']):.6e} |"
        )

    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            f"- Best by final Global-Phase PSNR: **{best_psnr['method_pretty']}** ({float(best_psnr['final_psnr_db']):.4f} dB).",
            f"- Best by final loss: **{best_loss['method_pretty']}** ({float(best_loss['final_loss']):.6e}).",
            "",
            "## Artifacts",
            "",
            f"- Global-phase PSNR curve: `{(output_dir / 'accuracy_vs_iterations.png').as_posix()}`",
            f"- Loss curve: `{(output_dir / 'loss_vs_iterations.png').as_posix()}`",
            f"- Curves CSV: `curve_<method>.csv`",
            f"- Summary CSV: `{(output_dir / 'summary.csv').as_posix()}`",
        ]
    )

    if method_settings is not None:
        lines.extend(["", "## Tuned Configurations", ""])
        for row in summary_rows:
            lines.append(
                f"- `{row['method']}`: iters={int(row['selected_iters'])}, "
                f"lr={float(row['recon_lr']):.3e}, cfg={row['config_json']}"
            )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_method_cfg(args: argparse.Namespace) -> Dict[str, float]:
    return {
        "eps": args.eps,
        "twf_alpha": args.twf_alpha,
        "median_twf_alpha": args.median_twf_alpha,
        "taf_alpha": args.taf_alpha,
        "raf_beta": args.raf_beta,
        "rwf_eps": args.rwf_eps,
        "itwf_alpha": args.itwf_alpha,
        "itwf_keep_prob": args.itwf_keep_prob,
        "prime_beta": args.prime_beta,
        "prime_eps": args.prime_eps,
    }


def build_init_cfg(args: argparse.Namespace) -> Dict[str, float | int]:
    return {
        "init_eps": args.init_eps,
        "init_power_iters": int(args.init_power_iters),
        "init_trunc_alpha": args.init_trunc_alpha,
        "init_opi_rho": args.init_opi_rho,
        "init_null_rho": args.init_null_rho,
        "init_opi_step": args.init_opi_step,
        "init_null_step": args.init_null_step,
        "init_tpm_keep_ratio": args.init_tpm_keep_ratio,
        "init_altproj_iters": int(args.init_altproj_iters),
        "init_amp_iters": int(args.init_amp_iters),
        "init_amp_step": args.init_amp_step,
        "init_amp_damp": args.init_amp_damp,
        "init_phasemax_iters": int(args.init_phasemax_iters),
        "init_phasemax_anchor_weight": args.init_phasemax_anchor_weight,
    }


@torch.no_grad()
def build_fixed_measurement_dataset(
    sensing: Y1FourierSensing,
    x: torch.Tensor,
    snr_db: float | None,
    batch_size: int,
    device: torch.device,
    cdtype,
) -> TensorDataset:
    dataset = TensorDataset(x)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    y_batches: List[torch.Tensor] = []

    for xb_cpu, in loader:
        xb = xb_cpu.to(device=device, dtype=cdtype)
        yb = sensing.measure(xb, snr_db=snr_db).to("cpu")
        y_batches.append(yb)

    y = torch.cat(y_batches, dim=0)
    return TensorDataset(x.contiguous(), y.contiguous())


def evaluate_method_on_fixed_measurements(
    sensing: Y1FourierSensing,
    dataset: TensorDataset,
    method_name: str,
    method_cfg: Dict[str, float],
    iters: int,
    lr: float,
    batch_size: int,
    seed: int,
    device: torch.device,
    cdtype,
) -> Dict[str, List[float]]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    psnr_sum = torch.zeros(iters + 1, dtype=torch.float64)
    loss_sum = torch.zeros(iters + 1, dtype=torch.float64)
    total_count = 0

    for batch_idx, (xb_cpu, yb_cpu) in enumerate(loader):
        xb = xb_cpu.to(device=device, dtype=cdtype)
        yb = yb_cpu.to(device=device, dtype=yb_cpu.dtype)
        _, history = reconstruct_with_history(
            y1=yb,
            sensing=sensing,
            method_name=method_name,
            method_cfg=method_cfg,
            iters=iters,
            lr=lr,
            seed=seed + batch_idx,
            update_rule=args.update_rule,
            x_true=xb.reshape(xb.shape[0], -1),
            show_progress=False,
        )
        weight = xb.shape[0]
        psnr_sum += torch.tensor(history["psnr"], dtype=torch.float64) * weight
        loss_sum += torch.tensor(history["loss"], dtype=torch.float64) * weight
        total_count += weight

    scale = float(max(total_count, 1))
    return {
        "iter": [float(i) for i in range(iters + 1)],
        "psnr": (psnr_sum / scale).tolist(),
        "loss": (loss_sum / scale).tolist(),
    }


def _is_better_tuning_result(
    candidate: Dict[str, float | str],
    incumbent: Optional[Dict[str, float | str]],
) -> bool:
    if incumbent is None:
        return True

    cand_psnr = float(candidate["best_val_psnr_db"])
    best_psnr = float(incumbent["best_val_psnr_db"])
    if cand_psnr > best_psnr + 1e-9:
        return True
    if cand_psnr < best_psnr - 1e-9:
        return False

    cand_loss = float(candidate["final_loss"])
    best_loss = float(incumbent["final_loss"])
    if cand_loss < best_loss - 1e-12:
        return True
    if cand_loss > best_loss + 1e-12:
        return False

    return int(candidate["selected_iters"]) < int(incumbent["selected_iters"])


def _write_tuning_summary_csv(summary_rows: List[Dict[str, float | str]], output_path: Path):
    fieldnames = [
        "method",
        "method_pretty",
        "best_val_psnr_db",
        "final_val_psnr_db",
        "selected_iters",
        "recon_lr",
        "final_loss",
        "config_json",
        "search_trials",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)


def _write_tuning_report(
    output_path: Path,
    summary_rows: List[Dict[str, float | str]],
    args: argparse.Namespace,
    output_dir: Path,
):
    best = summary_rows[0]
    lines = [
        "# Hyperparameter Tuning Report",
        "",
        f"- Dataset: `{args.dataset}`",
        f"- Image size: `{args.n}x{args.n}`",
        f"- y1 snapshots: `{args.snap_y1}`",
        f"- Coded aperture design: `{args.coded_aperture_design}`",
        f"- Update rule: `{args.update_rule}`",
        f"- Validation samples used for tuning: `{args.tune_samples}`",
        f"- Maximum iterations explored per trial: `{args.tune_max_iters}`",
        f"- Noise level (SNR): `{args.snr_db} dB`",
        f"- Initialization policy: `disabled (no-init tuning only)`",
        "",
        "## Ranking by Best Validation Global-Phase PSNR",
        "",
        "| Rank | Method | Best Val PSNR (dB) | Final Val PSNR (dB) | Selected Iters | Recon LR | Trials |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(summary_rows, start=1):
        lines.append(
            f"| {idx} | {row['method_pretty']} | {float(row['best_val_psnr_db']):.4f} | "
            f"{float(row['final_val_psnr_db']):.4f} | {int(row['selected_iters'])} | "
            f"{float(row['recon_lr']):.3e} | {int(row['search_trials'])} |"
        )

    lines.extend(
        [
            "",
            "## Best Tuned Method",
            "",
            f"- Method: **{best['method_pretty']}**",
            f"- Best validation PSNR: **{float(best['best_val_psnr_db']):.4f} dB**",
            f"- Selected iterations: `{int(best['selected_iters'])}`",
            f"- Reconstruction LR: `{float(best['recon_lr']):.3e}`",
            f"- Tuned config: `{best['config_json']}`",
            "",
            "## Artifacts",
            "",
            f"- Validation PSNR curve: `{(output_dir / 'tuning_accuracy_vs_iterations.png').as_posix()}`",
            f"- Validation loss curve: `{(output_dir / 'tuning_loss_vs_iterations.png').as_posix()}`",
            f"- Summary CSV: `{(output_dir / 'tuning_summary.csv').as_posix()}`",
            f"- Best configs JSON: `{(output_dir / 'best_method_configs.json').as_posix()}`",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def tune_reconstruction_methods(
    sensing: Y1FourierSensing,
    val_x: torch.Tensor,
    method_names: List[str],
    base_method_cfg: Dict[str, float],
    args: argparse.Namespace,
    device: torch.device,
    cdtype,
) -> Tuple[List[Dict[str, float | str]], Dict[str, Dict[str, object]], Path]:
    val_count = min(args.tune_samples, val_x.shape[0])
    x_val = val_x[:val_count].contiguous()
    val_dataset = build_fixed_measurement_dataset(
        sensing=sensing,
        x=x_val,
        snr_db=args.snr_db,
        batch_size=args.batch_size,
        device=device,
        cdtype=cdtype,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.results_dir) / f"tuning_run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    lr_candidates = _merge_search_values(args.recon_lr, args.tune_lr_grid)
    summary_rows: List[Dict[str, float | str]] = []
    method_settings: Dict[str, Dict[str, object]] = {}
    curves: Dict[str, Dict[str, List[float]]] = {}

    for method_idx, method_name in enumerate(method_names):
        candidates = _iter_tuning_candidates(method_name, base_method_cfg, lr_candidates)
        best_row: Optional[Dict[str, float | str]] = None
        best_history: Optional[Dict[str, List[float]]] = None
        best_setting: Optional[Dict[str, object]] = None

        pbar = tqdm(
            candidates,
            desc=f"Tuning {METHOD_PRETTY_NAMES[method_name]}",
            leave=False,
        )
        for trial_idx, candidate in enumerate(pbar):
            method_cfg = dict(candidate["method_cfg"])
            lr = float(candidate["lr"])
            history = evaluate_method_on_fixed_measurements(
                sensing=sensing,
                dataset=val_dataset,
                method_name=method_name,
                method_cfg=method_cfg,
                iters=args.tune_max_iters,
                lr=lr,
                batch_size=args.batch_size,
                seed=args.seed + 10000 * method_idx + 100 * trial_idx,
                device=device,
                cdtype=cdtype,
            )
            best_idx = max(range(len(history["psnr"])), key=lambda i: history["psnr"][i])
            row: Dict[str, float | str] = {
                "method": method_name,
                "method_pretty": METHOD_PRETTY_NAMES[method_name],
                "best_val_psnr_db": history["psnr"][best_idx],
                "final_val_psnr_db": history["psnr"][-1],
                "selected_iters": int(history["iter"][best_idx]),
                "recon_lr": lr,
                "final_loss": history["loss"][-1],
                "config_json": json.dumps(_serialize_method_cfg(method_cfg), sort_keys=True),
                "search_trials": len(candidates),
            }
            if _is_better_tuning_result(row, best_row):
                best_row = row
                best_history = history
                best_setting = {
                    "method_cfg": method_cfg,
                    "lr": lr,
                    "iters": int(history["iter"][best_idx]),
                }

            pbar.set_postfix(
                psnr=f"{float(row['best_val_psnr_db']):.2f}",
                iter=int(row["selected_iters"]),
                lr=f"{lr:.1e}",
            )

        if best_row is None or best_history is None or best_setting is None:
            raise RuntimeError(f"No tuning result produced for method {method_name}.")

        summary_rows.append(best_row)
        curves[method_name] = best_history
        method_settings[method_name] = best_setting

    summary_rows.sort(key=lambda r: float(r["best_val_psnr_db"]), reverse=True)

    _plot_curves(
        curves,
        key="psnr",
        ylabel="Validation Global-Phase PSNR (dB)",
        output_path=output_dir / "tuning_accuracy_vs_iterations.png",
    )
    _plot_curves(
        curves,
        key="loss",
        ylabel="Validation Loss",
        output_path=output_dir / "tuning_loss_vs_iterations.png",
        logy=True,
    )
    _write_curves_csv(curves, output_dir)
    _write_tuning_summary_csv(summary_rows, output_dir / "tuning_summary.csv")
    _write_tuning_report(output_dir / "tuning_report.md", summary_rows, args, output_dir)

    serializable_settings = {
        name: {
            "lr": float(settings["lr"]),
            "iters": int(settings["iters"]),
            "method_cfg": _serialize_method_cfg(settings["method_cfg"]),
        }
        for name, settings in method_settings.items()
    }
    (output_dir / "best_method_configs.json").write_text(
        json.dumps(serializable_settings, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    best = summary_rows[0]
    print(
        f"Best tuned method on validation: {best['method_pretty']} "
        f"({float(best['best_val_psnr_db']):.4f} dB). Results: {output_dir}"
    )
    return summary_rows, method_settings, output_dir


def evaluate_single_method(
    sensing: Y1FourierSensing,
    test_x: torch.Tensor,
    method_name: str,
    method_cfg: Dict[str, float],
    iters: int,
    lr: float,
    args: argparse.Namespace,
    device: torch.device,
    cdtype,
):
    test_ds = TensorDataset(test_x)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    total_psnr = 0.0
    total_count = 0

    pbar = tqdm(test_dl, desc=f"Full test ({METHOD_PRETTY_NAMES[method_name]})", leave=False)
    for batch_idx, (xb_cpu,) in enumerate(pbar):
        xb = xb_cpu.to(device=device, dtype=cdtype)
        bsz = xb.shape[0]
        y1 = sensing.measure(xb, snr_db=args.snr_db)
        xh = reconstruct_phase_only(
            y1,
            sensing,
            method_name=method_name,
            method_cfg=method_cfg,
            iters=iters,
            lr=lr,
            seed=args.seed + 1000 + batch_idx,
            update_rule=args.update_rule,
        )
        psnr_batch = global_phase_psnr(xh, xb.reshape(bsz, args.n * args.n), reduce="mean")
        total_psnr += float(psnr_batch) * bsz
        total_count += bsz
        pbar.set_postfix(psnr=f"{float(psnr_batch):.2f}")

    avg_psnr = total_psnr / max(total_count, 1)
    print(
        f"Full-test global-phase PSNR ({METHOD_PRETTY_NAMES[method_name]}): {avg_psnr:.4f} dB "
        f"[iters={iters}, lr={lr:.3e}]"
    )


def run_comparison(
    sensing: Y1FourierSensing,
    test_x: torch.Tensor,
    method_names: List[str],
    method_settings: Dict[str, Dict[str, object]],
    args: argparse.Namespace,
    device: torch.device,
    cdtype,
) -> Tuple[List[Dict[str, float | str]], Path]:
    curve_count = min(args.curve_samples, test_x.shape[0])
    x_curve = test_x[:curve_count].contiguous()
    curve_dataset = build_fixed_measurement_dataset(
        sensing=sensing,
        x=x_curve,
        snr_db=args.snr_db,
        batch_size=args.batch_size,
        device=device,
        cdtype=cdtype,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.results_dir) / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    curves: Dict[str, Dict[str, List[float]]] = {}
    for idx, method_name in enumerate(method_names):
        settings = method_settings[method_name]
        print(
            f"Running {METHOD_PRETTY_NAMES[method_name]} "
            f"[iters={int(settings['iters'])}, lr={float(settings['lr']):.3e}]..."
        )
        history = evaluate_method_on_fixed_measurements(
            sensing=sensing,
            dataset=curve_dataset,
            method_name=method_name,
            method_cfg=dict(settings["method_cfg"]),
            iters=int(settings["iters"]),
            lr=float(settings["lr"]),
            batch_size=args.batch_size,
            seed=args.seed + 20000 + idx,
            device=device,
            cdtype=cdtype,
        )
        curves[method_name] = history

    _plot_curves(
        curves,
        key="psnr",
        ylabel="Global-Phase PSNR (dB)",
        output_path=output_dir / "accuracy_vs_iterations.png",
    )
    _plot_curves(
        curves,
        key="loss",
        ylabel="Intensity Loss",
        output_path=output_dir / "loss_vs_iterations.png",
        logy=True,
    )
    _write_curves_csv(curves, output_dir)

    summary_rows = _build_summary(curves, method_settings=method_settings)
    _write_summary_csv(summary_rows, output_dir / "summary.csv")
    _write_report(output_dir / "report.md", summary_rows, args, output_dir, method_settings=method_settings)

    best = summary_rows[0]
    print(
        f"Best method by final PSNR: {best['method_pretty']} "
        f"({float(best['final_psnr_db']):.4f} dB). Results: {output_dir}"
    )
    return summary_rows, output_dir


def _build_init_summary(curves: Dict[str, Dict[str, List[float]]]) -> List[Dict[str, float | str]]:
    rows: List[Dict[str, float | str]] = []
    for init_name, history in curves.items():
        psnr_vals = history["psnr"]
        loss_vals = history["loss"]
        best_idx = max(range(len(psnr_vals)), key=lambda i: psnr_vals[i])
        rows.append(
            {
                "init_method": init_name,
                "init_pretty": INIT_PRETTY_NAMES[init_name],
                "final_psnr_db": psnr_vals[-1],
                "best_psnr_db": psnr_vals[best_idx],
                "iter_best_psnr": history["iter"][best_idx],
                "final_loss": loss_vals[-1],
                "min_loss": min(loss_vals),
            }
        )
    rows.sort(key=lambda r: float(r["final_psnr_db"]), reverse=True)
    return rows


def _write_init_summary_csv(summary_rows: List[Dict[str, float | str]], output_path: Path):
    fieldnames = [
        "init_method",
        "init_pretty",
        "final_psnr_db",
        "best_psnr_db",
        "iter_best_psnr",
        "final_loss",
        "min_loss",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)


def _write_init_report(
    output_path: Path,
    summary_rows: List[Dict[str, float | str]],
    args: argparse.Namespace,
    output_dir: Path,
    fixed_method_name: str,
):
    best = summary_rows[0]
    best_loss = min(summary_rows, key=lambda r: float(r["final_loss"]))

    lines = [
        "# Initialization Methods Benchmark",
        "",
        f"- Dataset: `{args.dataset}`",
        f"- Image size: `{args.n}x{args.n}`",
        f"- Fixed reconstruction method (selected from no-init benchmark): `{METHOD_PRETTY_NAMES[fixed_method_name]}`",
        f"- Coded aperture design: `{args.coded_aperture_design}`",
        f"- Update rule: `{args.update_rule}`",
        f"- Reconstruction iterations: `{args.recon_iters}`",
        f"- Curve samples: `{args.curve_samples}`",
        "",
        "## Ranking by Final Global-Phase PSNR",
        "",
        "| Rank | Initialization | Final Global-Phase PSNR (dB) | Best Global-Phase PSNR (dB) | Iter@Best | Final Loss |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(summary_rows, start=1):
        lines.append(
            f"| {idx} | {row['init_pretty']} | {float(row['final_psnr_db']):.4f} | "
            f"{float(row['best_psnr_db']):.4f} | {float(row['iter_best_psnr']):.0f} | "
            f"{float(row['final_loss']):.6e} |"
        )

    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            f"- Best by final Global-Phase PSNR: **{best['init_pretty']}** ({float(best['final_psnr_db']):.4f} dB).",
            f"- Best by final loss: **{best_loss['init_pretty']}** ({float(best_loss['final_loss']):.6e}).",
            "",
            "## Artifacts",
            "",
            f"- Global-phase PSNR curve: `{(output_dir / 'init_accuracy_vs_iterations.png').as_posix()}`",
            f"- Loss curve: `{(output_dir / 'init_loss_vs_iterations.png').as_posix()}`",
            f"- Curves CSV: `curve_<init_method>.csv`",
            f"- Summary CSV: `{(output_dir / 'init_summary.csv').as_posix()}`",
        ]
    )

    surrogate_methods = [k for k in summary_rows if str(k["init_method"]) in INIT_SURROGATE_NOTES]
    if surrogate_methods:
        lines.extend(["", "## Surrogate Notes", ""])
        for row in surrogate_methods:
            init_id = str(row["init_method"])
            lines.append(f"- `{init_id}`: {INIT_SURROGATE_NOTES[init_id]}")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_initialization_comparison(
    sensing: Y1FourierSensing,
    test_x: torch.Tensor,
    recon_method_name: str,
    init_method_names: List[str],
    method_cfg: Dict[str, float],
    init_cfg: Dict[str, float],
    args: argparse.Namespace,
    device: torch.device,
    cdtype,
) -> Tuple[List[Dict[str, float | str]], Path]:
    curve_count = min(args.curve_samples, test_x.shape[0])
    x_curve = test_x[:curve_count].to(device=device, dtype=cdtype)
    y_curve = sensing.measure(x_curve, snr_db=args.snr_db)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.results_dir) / f"init_run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    curves: Dict[str, Dict[str, List[float]]] = {}
    for idx, init_name in enumerate(init_method_names):
        print(
            f"Running init {INIT_PRETTY_NAMES[init_name]} with fixed "
            f"{METHOD_PRETTY_NAMES[recon_method_name]}..."
        )
        init_fn = INIT_METHODS[init_name]
        x0 = init_fn(y_curve, sensing, init_cfg, args.seed + 30000 + idx)
        _, history = reconstruct_with_history(
            y_curve,
            sensing,
            method_name=recon_method_name,
            method_cfg=method_cfg,
            iters=args.recon_iters,
            lr=args.recon_lr,
            seed=args.seed + 31000 + idx,
            update_rule=args.update_rule,
            x0=x0,
            x_true=x_curve.reshape(curve_count, args.n * args.n),
            show_progress=False,
        )
        curves[init_name] = history

    _plot_curves(
        curves,
        key="psnr",
        ylabel="Global-Phase PSNR (dB)",
        output_path=output_dir / "init_accuracy_vs_iterations.png",
        label_map=INIT_PRETTY_NAMES,
    )
    _plot_curves(
        curves,
        key="loss",
        ylabel="Intensity Loss",
        output_path=output_dir / "init_loss_vs_iterations.png",
        logy=True,
        label_map=INIT_PRETTY_NAMES,
    )
    _write_curves_csv(curves, output_dir)

    summary_rows = _build_init_summary(curves)
    _write_init_summary_csv(summary_rows, output_dir / "init_summary.csv")
    _write_init_report(
        output_path=output_dir / "init_report.md",
        summary_rows=summary_rows,
        args=args,
        output_dir=output_dir,
        fixed_method_name=recon_method_name,
    )

    best = summary_rows[0]
    print(
        f"Best initialization by final PSNR: {best['init_pretty']} "
        f"({float(best['final_psnr_db']):.4f} dB). Results: {output_dir}"
    )
    return summary_rows, output_dir


def build_argparser():
    parser = argparse.ArgumentParser(description="Y1-only phase retrieval with multiple reconstruction methods.")
    parser.add_argument("--dataset", type=str, default="STL10", choices=["STL10"])
    parser.add_argument("--n", type=int, default=96, help="Image side length. STL10 default is 96.")
    parser.add_argument("--snap-y1", type=int, default=6, help="Number of y1 phase masks.")
    parser.add_argument("--coded-aperture-design", type=str, default="random_gaussian", choices=["fisher", "random_dct", "random_gaussian"], help="Design for y1 coded apertures.",)
    parser.add_argument("--use-fisher-design", action=argparse.BooleanOptionalAction, default=False,
        help="Enable Fisher mask optimization when --coded-aperture-design=fisher.",)
    parser.add_argument("--kx", type=int, default=8, help="DCT subspace size in x for mask design.")
    parser.add_argument("--ky", type=int, default=8, help="DCT subspace size in y for mask design.")
    parser.add_argument("--fisher-steps", type=int, default=120, help="Fisher update steps for y1 mask design.")
    parser.add_argument("--fisher-lr", type=float, default=0.05, help="Fisher update learning rate.")
    parser.add_argument("--fisher-smooth", type=float, default=0.8, help="Gaussian smoothing in Fisher updates.")

    parser.add_argument("--recon-iters", type=int, default=200, help="Reconstruction iterations for each method.")
    parser.add_argument("--recon-lr", type=float, default=0.0005, help="Reconstruction step size.")
    parser.add_argument("--recon-method", type=str, default="wf", choices=sorted(RECON_METHODS.keys()))
    parser.add_argument("--update-rule", type=str, default="unit_modulus_projected", choices=sorted(UPDATE_RULES.keys()))

    parser.add_argument("--methods", nargs="+", default=_default_method_list(), choices=sorted(RECON_METHODS.keys()))
    parser.add_argument("--curve-samples", type=int, default=512, help="Number of test samples used for curves.")
    parser.add_argument("--run-tuning", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-comparison", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-init-comparison", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-full-test", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init-methods", nargs="+", default=_default_init_list(), choices=sorted(INIT_METHODS.keys()),
        help="Initialization methods to test with the fixed best no-init reconstruction method.",
    )
    parser.add_argument("--snr-db", type=float, default=30.0, help="Measurement SNR for y1.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-train", type=int, default=20000, help="Training samples used for Fisher masks.")
    parser.add_argument("--n-test", type=int, default=5000, help="Test samples loaded from STL10.")
    parser.add_argument("--phase-mode", type=str, default="signed_pi", choices=["signed_pi", "zero_to_2pi", "unit_interval"], help="Phase encoding applied when complexifying dataset images.")
    parser.add_argument("--tune-samples", type=int, default=512, help="Validation samples used for hyperparameter tuning.")
    parser.add_argument("--tune-max-iters", type=int, default=200, help="Maximum iterations evaluated per tuning trial.")
    parser.add_argument("--tune-lr-grid", nargs="+", type=float, default=[1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
        help="Learning-rate candidates explored during tuning.",
    )
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--results-dir", type=str, default="./results/reconstruction_methods")

    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--twf-alpha", type=float, default=2.5)
    parser.add_argument("--median-twf-alpha", type=float, default=2.0)
    parser.add_argument("--taf-alpha", type=float, default=0.2)
    parser.add_argument("--raf-beta", type=float, default=0.5)
    parser.add_argument("--rwf-eps", type=float, default=1e-3)
    parser.add_argument("--itwf-alpha", type=float, default=2.5)
    parser.add_argument("--itwf-keep-prob", type=float, default=0.2)
    parser.add_argument("--prime-beta", type=float, default=0.5)
    parser.add_argument("--prime-eps", type=float, default=1e-3)

    parser.add_argument("--init-eps", type=float, default=1e-8)
    parser.add_argument("--init-power-iters", type=int, default=30)
    parser.add_argument("--init-trunc-alpha", type=float, default=4.0)
    parser.add_argument("--init-opi-rho", type=float, default=0.1)
    parser.add_argument("--init-null-rho", type=float, default=0.05)
    parser.add_argument("--init-opi-step", type=float, default=0.3)
    parser.add_argument("--init-null-step", type=float, default=0.3)
    parser.add_argument("--init-tpm-keep-ratio", type=float, default=0.25)
    parser.add_argument("--init-altproj-iters", type=int, default=10)
    parser.add_argument("--init-amp-iters", type=int, default=8)
    parser.add_argument("--init-amp-step", type=float, default=0.15)
    parser.add_argument("--init-amp-damp", type=float, default=0.2)
    parser.add_argument("--init-phasemax-iters", type=int, default=12)
    parser.add_argument("--init-phasemax-anchor-weight", type=float, default=0.2)
    return parser


def main(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype, cdtype = get_dtypes(args.precision)
    method_cfg = build_method_cfg(args)
    init_cfg = build_init_cfg(args)

    print(f"Dataset: {args.dataset} | n={args.n} | y1 snapshots={args.snap_y1}")
    print(f"Coded aperture design: {args.coded_aperture_design}")
    print(f"Update rule: {args.update_rule}")
    print(f"Device: {device}")
    print(f"Phase encoding: {args.phase_mode}")
    _, _, _, _, _, _, testloader, trainloader, valloader = get_dataset(
        args.dataset,
        args.data_dir,
        args.batch_size,
        (args.n, args.n),
        validation_size=0.1,
        complexify=True,
        force_gray=True,
        phase_mode=args.phase_mode,
    )

    test_x = collect_phase_only_from_loader(testloader, args.n_test, "cpu", cdtype)
    val_x = None
    if args.run_tuning:
        val_x = collect_phase_only_from_loader(valloader, args.tune_samples, "cpu", cdtype)

    g = torch.Generator(device=device)
    g.manual_seed(args.seed)

    if args.coded_aperture_design == "fisher":
        basis = dct2_lowfreq_basis(args.n, args.kx, args.ky, dtype, device)
        c1_init = gen_mask_from_basis(basis, g, args.n, args.snap_y1, dtype).to(device=device, dtype=dtype)
        if args.use_fisher_design:
            train_x = collect_phase_only_from_loader(trainloader, args.n_train, "cpu", cdtype)
            print("Designing y1 masks with Fisher surrogate...")
            c1 = fisher_update_c1_dataset(
                c1_init,
                train_x,
                steps=args.fisher_steps,
                lr=args.fisher_lr,
                sigma=args.fisher_smooth,
                batch_size=args.batch_size,
            )
        else:
            c1 = c1_init
            print("Fisher design disabled; using initial random DCT masks (no Fisher update).")
    elif args.coded_aperture_design == "random_dct":
        basis = dct2_lowfreq_basis(args.n, args.kx, args.ky, dtype, device)
        c1 = gen_mask_from_basis(basis, g, args.n, args.snap_y1, dtype).to(device=device, dtype=dtype)
        print("Using random DCT y1 coded apertures (no Fisher update).")
    elif args.coded_aperture_design == "random_gaussian":
        c1 = gen_random_gaussian_masks(
            rng=g,
            n=args.n,
            snapshots=args.snap_y1,
            dtype=dtype,
            device=device,
        ).to(device=device, dtype=dtype)
        print("Using random Gaussian y1 coded apertures (no Fisher update).")
    else:
        raise ValueError(f"Unknown coded-aperture design: {args.coded_aperture_design}")

    sensing = Y1FourierSensing(c1, dtype, cdtype, device)

    method_settings = _make_default_method_settings(
        method_names=args.methods,
        method_cfg=method_cfg,
        lr=args.recon_lr,
        iters=args.recon_iters,
    )
    tuning_rows = None
    comparison_rows = None
    best_method = args.recon_method

    if args.run_tuning:
        if val_x is None:
            raise RuntimeError("Validation data was not collected for tuning.")
        tuning_rows, method_settings, tuning_out_dir = tune_reconstruction_methods(
            sensing=sensing,
            val_x=val_x,
            method_names=args.methods,
            base_method_cfg=method_cfg,
            args=args,
            device=device,
            cdtype=cdtype,
        )
        best_method = str(tuning_rows[0]["method"])
        print(f"Tuning report: {(tuning_out_dir / 'tuning_report.md').as_posix()}")

    if args.run_comparison:
        comparison_rows, out_dir = run_comparison(
            sensing=sensing,
            test_x=test_x,
            method_names=args.methods,
            method_settings=method_settings,
            args=args,
            device=device,
            cdtype=cdtype,
        )
        best_method = str(comparison_rows[0]["method"])
        print(f"Comparison report: {(out_dir / 'report.md').as_posix()}")

    if args.run_init_comparison:
        if not args.run_tuning and not args.run_comparison:
            print(
                "Initialization comparison requested without tuned/no-init benchmark; "
                f"using --recon-method={args.recon_method} as fixed solver."
            )
        recon_method_name = best_method if (args.run_tuning or args.run_comparison) else args.recon_method
        init_summary_rows, init_out_dir = run_initialization_comparison(
            sensing=sensing,
            test_x=test_x,
            recon_method_name=recon_method_name,
            init_method_names=args.init_methods,
            method_cfg=method_cfg,
            init_cfg=init_cfg,
            args=args,
            device=device,
            cdtype=cdtype,
        )
        del init_summary_rows
        print(f"Initialization report: {(init_out_dir / 'init_report.md').as_posix()}")

    if args.run_full_test:
        method_to_run = best_method
        settings = method_settings.get(
            method_to_run,
            {
                "method_cfg": dict(method_cfg),
                "lr": float(args.recon_lr),
                "iters": int(args.recon_iters),
            },
        )
        evaluate_single_method(
            sensing=sensing,
            test_x=test_x,
            method_name=method_to_run,
            method_cfg=dict(settings["method_cfg"]),
            iters=int(settings["iters"]),
            lr=float(settings["lr"]),
            args=args,
            device=device,
            cdtype=cdtype,
        )


if __name__ == "__main__":
    parser = build_argparser()
    main(parser.parse_args())
