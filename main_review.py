from __future__ import annotations

import argparse
import csv
import json
import math
import warnings
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from utils import (
    add_awgn_from_snr,
    collect_phase_only_from_loader,
    dct2_lowfreq_basis,
    fft2c,
    fisher_update_c1_dataset,
    gen_mask_from_basis,
    gen_random_gaussian_masks,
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

UPDATE_RULES = {
    "euclidean": "Euclidean",
    "unit_modulus_projected": "Unit-Modulus Projected",
    "phase_tangent": "Phase Tangent",
}


COMMON_EXECUTION_TUNING_PRESETS: List[Tuple[str, str, bool]] = [
    ("unit_modulus_projected", "truncated_spectral", True),
    ("phase_tangent", "truncated_spectral", True),
    ("euclidean", "truncated_spectral", False),
    ("unit_modulus_projected", "alternating_projection", True),
    ("phase_tangent", "alternating_projection", True),
    ("euclidean", "alternating_projection", False),
]


METHOD_EXTRA_EXECUTION_TUNING_PRESETS: Dict[str, List[Tuple[str, str, bool]]] = {}


@dataclass
class Observation:
    x: torch.Tensor
    y: torch.Tensor
    u: torch.Tensor
    abs_u: torch.Tensor
    sqrt_y: torch.Tensor
    residual_int: torch.Tensor
    residual_amp: torch.Tensor
    direction: torch.Tensor


@dataclass
class MethodRunConfig:
    iters: int
    lr: float
    method_cfg: Dict[str, float]
    update_rule: Optional[str] = None
    init_name: Optional[str] = None
    project_init: Optional[bool] = None
    init_power_iters: Optional[int] = None


class ReviewCodedDiffractionPhysics:
    """DeepInverse-style split between the linear field operator B and |B(x)|^2."""

    def __init__(self, c1_imgs: torch.Tensor, dtype, cdtype, device: torch.device, normalize_operator: bool = True):
        self.c1_imgs = c1_imgs.to(device=device, dtype=dtype)
        self.dtype = dtype
        self.cdtype = cdtype
        self.device = device
        self.snapshots, self.n, _ = self.c1_imgs.shape
        self.scale = 1.0 / math.sqrt(self.snapshots) if normalize_operator else 1.0
        self.phase = torch.exp(1j * self.c1_imgs.to(cdtype)).unsqueeze(0)
        self.phase_conj = self.phase.conj()
        self.linear_physics = None
        self.phase_retrieval = None

        try:
            import deepinv as dinv

            def _B(x: torch.Tensor, **kwargs) -> torch.Tensor:
                del kwargs
                return self.scale * fft2c(x.to(self.cdtype) * self.phase)

            def _B_adjoint(y: torch.Tensor, **kwargs) -> torch.Tensor:
                del kwargs
                tmp = ifft2c(y.to(self.cdtype))
                return self.scale * (self.phase_conj * tmp).sum(dim=1, keepdim=True)

            self.linear_physics = dinv.physics.LinearPhysics(A=_B, A_adjoint=_B_adjoint, img_size=(1, self.n, self.n))
            self.phase_retrieval = dinv.physics.PhaseRetrieval(self.linear_physics)
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"DeepInverse unavailable ({exc}); using manual forward/adjoint.", RuntimeWarning)

    def _reshape_signal(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], 1, self.n, self.n).to(device=self.device, dtype=self.cdtype)

    def field(self, x: torch.Tensor) -> torch.Tensor:
        x_img = self._reshape_signal(x)
        if self.linear_physics is not None:
            return self.linear_physics.A(x_img)
        return self.scale * fft2c(x_img * self.phase)

    def field_adjoint(self, q: torch.Tensor) -> torch.Tensor:
        if self.linear_physics is not None:
            return self.linear_physics.A_adjoint(q.to(self.cdtype)).reshape(q.shape[0], -1)
        tmp = ifft2c(q.to(self.cdtype))
        return (self.scale * (self.phase_conj * tmp).sum(dim=1)).reshape(q.shape[0], -1)

    def intensity_vjp(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        x_img = self._reshape_signal(x)
        if self.phase_retrieval is not None:
            return self.phase_retrieval.A_vjp(x_img, v.to(device=self.device, dtype=self.dtype)).reshape(x.shape[0], -1)
        return 2.0 * self.field_adjoint(self.field(x) * v.to(self.cdtype))

    def measure(self, x: torch.Tensor, snr_db: float | None = None) -> torch.Tensor:
        x_img = self._reshape_signal(x)
        if self.phase_retrieval is not None:
            y = self.phase_retrieval.A(x_img).to(self.dtype)
        else:
            y = self.field(x).abs().square().to(self.dtype)
        return add_awgn_from_snr(y, snr_db)

    def observe(self, x: torch.Tensor, y: torch.Tensor, eps: float) -> Observation:
        u = self.field(x)
        abs_u = u.abs()
        sqrt_y = torch.sqrt(y.clamp_min(0.0) + eps)
        return Observation(
            x=x,
            y=y,
            u=u,
            abs_u=abs_u,
            sqrt_y=sqrt_y,
            residual_int=abs_u.square() - y,
            residual_amp=abs_u - sqrt_y,
            direction=u / (abs_u + eps),
        )

    def spectral_init(self, y: torch.Tensor) -> torch.Tensor | None:
        if self.phase_retrieval is None:
            return None
        return self.phase_retrieval.A_dagger(y.to(device=self.device, dtype=self.dtype)).reshape(y.shape[0], -1).to(self.cdtype)


MethodFn = Callable[[Observation, ReviewCodedDiffractionPhysics, Dict[str, torch.Tensor], Dict[str, float], Optional[torch.Generator]], Tuple[torch.Tensor, Dict[str, torch.Tensor]]]
UpdateFn = Callable[[torch.Tensor, torch.Tensor, float, Dict[str, float]], torch.Tensor]


def _default_method_list() -> List[str]:
    return list(METHOD_PRETTY_NAMES.keys())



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


def _serialize_run_cfg(run_cfg: MethodRunConfig) -> Dict[str, object]:
    return {
        "iters": int(run_cfg.iters),
        "lr": float(run_cfg.lr),
        "method_cfg": _serialize_method_cfg(run_cfg.method_cfg),
        "update_rule": run_cfg.update_rule,
        "init_name": run_cfg.init_name,
        "project_init": bool(run_cfg.project_init),
        "init_power_iters": int(run_cfg.init_power_iters) if run_cfg.init_power_iters is not None else None,
    }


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


def _make_generator(seed: int, device: torch.device) -> torch.Generator:
    gen = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    gen.manual_seed(seed)
    return gen


def _random_unit_complex(bsz: int, n2: int, dtype, cdtype, device: torch.device, generator: torch.Generator) -> torch.Tensor:
    phase = 2.0 * torch.pi * torch.rand((bsz, n2), dtype=dtype, device=device, generator=generator)
    return torch.exp(1j * phase.to(cdtype))


def _project_unit_modulus(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / (x.abs() + eps)


def _normalize_batch_vectors(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / (torch.linalg.norm(x, dim=1, keepdim=True) + eps)


def _gaussian_kernel2d(size: int, sigma: float, dtype, device: torch.device) -> torch.Tensor:
    size = max(1, int(size))
    if size % 2 == 0:
        size += 1
    radius = size // 2
    axis = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    kernel_1d = torch.exp(-0.5 * (axis / max(float(sigma), 1e-8)) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(1e-12)
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    return kernel_2d.view(1, 1, size, size)


def _apply_gaussian_filter_complex(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    padding = kernel.shape[-1] // 2
    real = F.conv2d(x.real, kernel.to(dtype=x.real.dtype, device=x.device), padding=padding)
    imag = F.conv2d(x.imag, kernel.to(dtype=x.real.dtype, device=x.device), padding=padding)
    return torch.complex(real, imag)


def _top_measurement_support(y: torch.Tensor, p: float) -> Tuple[torch.Tensor, int]:
    bsz = y.shape[0]
    y_flat = y.reshape(bsz, -1)
    keep = max(1, min(y_flat.shape[1], int(math.ceil(y_flat.shape[1] / max(float(p), 1.0)))))
    idx = torch.topk(y_flat, k=keep, dim=1, largest=True, sorted=False).indices
    support = torch.zeros_like(y_flat)
    support.scatter_(1, idx, 1.0)
    return support.reshape_as(y), keep


def _spectral_power_init(
    y: torch.Tensor,
    physics: ReviewCodedDiffractionPhysics,
    iters: int,
    seed: int,
    eps: float,
    weight: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    bsz, _, n, _ = y.shape
    x = _random_unit_complex(
        bsz,
        n * n,
        physics.dtype,
        physics.cdtype,
        y.device,
        _make_generator(seed, y.device),
    )
    coeff = y if weight is None else weight
    if mask is not None:
        coeff = coeff * mask.to(coeff.dtype)
    coeff = coeff.to(physics.cdtype)

    for _ in range(max(1, iters)):
        u = physics.field(x)
        x = physics.field_adjoint(coeff * u)
        x = _normalize_batch_vectors(x, eps)
    return x


def _truncated_spectral_init(
    y: torch.Tensor,
    physics: ReviewCodedDiffractionPhysics,
    seed: int,
    cfg: Dict[str, float],
    init_power_iters: int,
) -> torch.Tensor:
    bsz, snapshots, n, _ = y.shape
    eps = cfg["eps"]
    support, keep = _top_measurement_support(y, cfg["init_truncated_p"])
    kernel = _gaussian_kernel2d(int(cfg["init_truncated_kernel_size"]), float(cfg["init_truncated_sigma"]), physics.dtype, y.device)
    x = torch.randn((bsz, n * n), generator=_make_generator(seed, y.device), dtype=physics.dtype, device=y.device).to(physics.cdtype)
    x = _normalize_batch_vectors(x, eps)

    for _ in range(max(1, init_power_iters)):
        x = physics.field_adjoint(support.to(physics.cdtype) * physics.field(x))
        x = _apply_gaussian_filter_complex(x.reshape(bsz, 1, n, n), kernel).reshape(bsz, -1)
        x = _normalize_batch_vectors(x, eps)

    normest = torch.sqrt(y.reshape(bsz, -1).mean(dim=1, keepdim=True).clamp_min(eps)).to(physics.cdtype)
    return x * normest


def _alternating_projection_init(
    y: torch.Tensor,
    physics: ReviewCodedDiffractionPhysics,
    iters: int,
    seed: int,
    eps: float,
) -> torch.Tensor:
    bsz, _, n, _ = y.shape
    x = _random_unit_complex(
        bsz,
        n * n,
        physics.dtype,
        physics.cdtype,
        y.device,
        _make_generator(seed, y.device),
    )
    sqrt_y = torch.sqrt(y.clamp_min(0.0) + eps).to(physics.cdtype)

    for _ in range(max(1, iters)):
        u = physics.field(x)
        u = sqrt_y * (u / (u.abs() + eps))
        x = physics.field_adjoint(u)
        x = _normalize_batch_vectors(x, eps)
    return x


def _taf_warm_init(
    y: torch.Tensor,
    physics: ReviewCodedDiffractionPhysics,
    seed: int,
    cfg: Dict[str, float],
    init_power_iters: int,
) -> torch.Tensor:
    x = physics.spectral_init(y)
    if x is None:
        warnings.warn(
            "DeepInverse spectral init unavailable; using manual power spectral init.",
            RuntimeWarning,
        )
        x = _spectral_power_init(y, physics, init_power_iters, seed, cfg["eps"])
    return _taf_refine_init(x, y, physics, seed, cfg, init_power_iters)


def _taf_refine_init(
    x: torch.Tensor,
    y: torch.Tensor,
    physics: ReviewCodedDiffractionPhysics,
    seed: int,
    cfg: Dict[str, float],
    init_power_iters: int,
) -> torch.Tensor:
    update_fn = UPDATES["unit_modulus_projected"]
    rng = _make_generator(seed, y.device)
    state: Dict[str, torch.Tensor] = {}
    obs = physics.observe(x, y, cfg["eps"])

    for _ in range(max(1, init_power_iters)):
        grad, state = taf_gradient(obs, physics, state, cfg, rng)
        x = update_fn(x, grad, 1.0, cfg)
        obs = physics.observe(x, y, cfg["eps"])
    return x


def _taf_ones_warm_init(
    y: torch.Tensor,
    physics: ReviewCodedDiffractionPhysics,
    seed: int,
    cfg: Dict[str, float],
    init_power_iters: int,
) -> torch.Tensor:
    bsz, _, n, _ = y.shape
    x = torch.ones((bsz, n * n), dtype=physics.cdtype, device=y.device)
    return _taf_refine_init(x, y, physics, seed=seed, cfg=cfg, init_power_iters=init_power_iters)


def _truncated_spectral_taf_warm_init(
    y: torch.Tensor,
    physics: ReviewCodedDiffractionPhysics,
    seed: int,
    cfg: Dict[str, float],
    init_power_iters: int,
) -> torch.Tensor:
    truncated_iters = max(1, int(init_power_iters) // 2)
    taf_iters = max(1, int(init_power_iters) - truncated_iters)
    x = _truncated_spectral_init(y, physics, seed, cfg, truncated_iters)
    return _taf_refine_init(x, y, physics, seed=seed, cfg=cfg, init_power_iters=taf_iters)


def _x_scale(obs: Observation, eps: float) -> torch.Tensor:
    norm_x = torch.linalg.norm(obs.x, dim=1, keepdim=True).clamp_min(eps)
    return norm_x.view(-1, 1, 1, 1) / math.sqrt(obs.x.shape[1])


def _inv_conj(u: torch.Tensor, eps: float) -> torch.Tensor:
    return u / (u.abs().square() + eps)


STABILIZED_INTENSITY_METHODS = {"wf", "prime"}
STABILIZED_BACKTRACK_SHRINK = 0.5
STABILIZED_BACKTRACK_MAX_STEPS = 12
STABILIZED_BACKTRACK_RELAXATION = 1.05

METHOD_EXTRA_LR_GRID: Dict[str, List[float]] = {
    "wf": [10.0, 30.0, 60.0, 100.0, 300.0],
    "prime": [10.0, 30.0, 100.0, 300.0],
}


METHOD_DEFAULT_RUN_CFG_OVERRIDES_INF: Dict[str, Dict[str, object]] = {
    "taf": {
        "iters": 200,
        "lr": 1.0,
        "update_rule": "unit_modulus_projected",
        "init_name": "truncated_spectral",
        "project_init": True,
        "init_power_iters": 100,
        "method_cfg": {
            "taf_alpha": 0.35,
        },
    },
    "raf": {
        "iters": 200,
        "lr": 3.0,
        "update_rule": "euclidean",
        "init_name": "truncated_spectral",
        "project_init": False,
        "init_power_iters": 100,
        "method_cfg": {
            "raf_beta": 1.0,
        },
    },
    "rwf": {
        "iters": 200,
        "lr": 1.0,
        "update_rule": "euclidean",
        "init_name": "truncated_spectral",
        "project_init": False,
        "init_power_iters": 100,
        "method_cfg": {
            "rwf_eps": 0.01,
        },
    },
    "twf": {
        "iters": 200,
        "lr": 3.0,
        "update_rule": "phase_tangent",
        "init_name": "truncated_spectral",
        "project_init": True,
        "init_power_iters": 100,
    },
    "median-twf": {
        "iters": 200,
        "lr": 3.0,
        "update_rule": "unit_modulus_projected",
        "init_name": "truncated_spectral",
        "project_init": True,
        "init_power_iters": 100,
        "method_cfg": {
            "median_twf_alpha": 4.0,
        },
    },
    "itwf": {
        "iters": 200,
        "lr": 1.0,
        "update_rule": "unit_modulus_projected",
        "init_name": "truncated_spectral",
        "project_init": True,
        "init_power_iters": 100,
        "method_cfg": {
            "itwf_alpha": 8.0,
        },
    },
    "wf": {
        "iters": 60,
        "lr": 60.0,
        "update_rule": "euclidean",
        "init_name": "truncated_spectral",
        "project_init": False,
        "init_power_iters": 100,
        "method_cfg": {
            "taf_alpha": 0.35,
        },
    },
    "prime": {
        "iters": 60,
        "lr": 0.1,
        "update_rule": "euclidean",
        "init_name": "truncated_spectral",
        "project_init": False,
        "init_power_iters": 100,
        "method_cfg": {
            "taf_alpha": 0.35,
            "prime_beta": 0.3,
        },
    },
}


METHOD_DEFAULT_RUN_CFG_OVERRIDES_NOISY: Dict[str, Dict[str, object]] = {
    **METHOD_DEFAULT_RUN_CFG_OVERRIDES_INF,
    "raf": {
        "iters": 80,
        "lr": 1.0,
        "update_rule": "unit_modulus_projected",
        "init_name": "truncated_spectral",
        "project_init": True,
        "init_power_iters": 100,
        "method_cfg": {
            "raf_beta": 1.0,
        },
    },
    "rwf": {
        "iters": 0,
        "lr": 0.0,
        "update_rule": "euclidean",
        "init_name": "truncated_spectral",
        "project_init": False,
        "init_power_iters": 100,
        "method_cfg": {
            "rwf_eps": 0.01,
        },
    },
    "twf": {
        "iters": 0,
        "lr": 0.0,
        "update_rule": "phase_tangent",
        "init_name": "truncated_spectral",
        "project_init": True,
        "init_power_iters": 100,
    },
    "median-twf": {
        "iters": 0,
        "lr": 0.0,
        "update_rule": "unit_modulus_projected",
        "init_name": "truncated_spectral",
        "project_init": True,
        "init_power_iters": 100,
        "method_cfg": {
            "median_twf_alpha": 4.0,
        },
    },
    "itwf": {
        "iters": 0,
        "lr": 0.0,
        "update_rule": "unit_modulus_projected",
        "init_name": "truncated_spectral",
        "project_init": True,
        "init_power_iters": 100,
        "method_cfg": {
            "itwf_alpha": 8.0,
            "itwf_keep_prob": 0.5,
        },
    },
    "wf": {
        "iters": 0,
        "lr": 0.0,
        "update_rule": "euclidean",
        "init_name": "truncated_spectral",
        "project_init": False,
        "init_power_iters": 100,
        "method_cfg": {
            "taf_alpha": 0.35,
        },
    },
    "prime": {
        "iters": 0,
        "lr": 0.0,
        "update_rule": "euclidean",
        "init_name": "truncated_spectral",
        "project_init": False,
        "init_power_iters": 100,
        "method_cfg": {
            "taf_alpha": 0.35,
            "prime_beta": 0.3,
        },
    },
}


def _measurement_count(obs: Observation) -> int:
    return max(int(obs.y[0].numel()), 1)


def _normalize_intensity_gradient(grad: torch.Tensor, obs: Observation) -> torch.Tensor:
    return grad / float(_measurement_count(obs))


def _method_lr_candidates(method_name: str, seed_lr: float, shared_grid: List[float]) -> List[float]:
    candidates = list(shared_grid)
    candidates.extend(METHOD_EXTRA_LR_GRID.get(method_name, []))
    return _merge_search_values(seed_lr, candidates)


def _twf_field_band_mask(obs: Observation, cfg: Dict[str, float]) -> torch.Tensor:
    scale = _x_scale(obs, cfg["eps"])
    return (obs.abs_u >= cfg["twf_z_lb"] * scale) & (obs.abs_u <= cfg["twf_z_ub"] * scale)


def _twf_residual_mask(obs: Observation, alpha_h: float, cfg: Dict[str, float]) -> torch.Tensor:
    scale = _x_scale(obs, cfg["eps"])
    resid_mean = obs.residual_int.abs().mean(dim=(1, 2, 3), keepdim=True)
    rhs = alpha_h * resid_mean * obs.abs_u / scale.clamp_min(cfg["eps"])
    return obs.residual_int.abs() <= rhs.clamp_min(cfg["eps"])


def wf_gradient(obs, physics, state, cfg, generator):
    del state, cfg, generator
    grad = physics.intensity_vjp(obs.x, obs.residual_int)
    return _normalize_intensity_gradient(grad, obs), {}


def twf_gradient(obs, physics, state, cfg, generator):
    del state, generator
    mask = _twf_field_band_mask(obs, cfg) & _twf_residual_mask(obs, cfg["twf_alpha_h"], cfg)
    q = mask.to(obs.abs_u.dtype).to(physics.cdtype) * obs.residual_int.to(physics.cdtype) * _inv_conj(obs.u, cfg["eps"])
    return physics.field_adjoint(q), {}


def median_twf_gradient(obs, physics, state, cfg, generator):
    del state, generator
    med = obs.residual_int.abs().reshape(obs.residual_int.shape[0], -1).median(dim=1).values.view(-1, 1, 1, 1)
    mask = _twf_field_band_mask(obs, cfg) & (obs.residual_int.abs() <= cfg["median_twf_alpha"] * med)
    q = mask.to(obs.abs_u.dtype).to(physics.cdtype) * obs.residual_int.to(physics.cdtype) * _inv_conj(obs.u, cfg["eps"])
    return physics.field_adjoint(q), {}


def taf_gradient(obs, physics, state, cfg, generator):
    del state, generator
    mask = (obs.abs_u >= cfg["taf_alpha"] * obs.sqrt_y).to(obs.abs_u.dtype)
    q = mask.to(physics.cdtype) * obs.residual_amp.to(physics.cdtype) * obs.direction
    return physics.field_adjoint(q), {}


def raf_gradient(obs, physics, state, cfg, generator):
    del state, generator
    weights = obs.abs_u / (obs.abs_u + cfg["raf_beta"] * obs.sqrt_y + cfg["eps"])
    q = weights.to(physics.cdtype) * obs.residual_amp.to(physics.cdtype) * obs.direction
    if cfg.get("raf_use_mask", 0.0) >= 0.5:
        q = q * (obs.abs_u >= cfg["taf_alpha"] * obs.sqrt_y).to(physics.cdtype)
    return physics.field_adjoint(q), {}


def rwf_gradient(obs, physics, state, cfg, generator):
    del state, generator
    smooth_direction = obs.u / torch.sqrt(obs.abs_u.square() + cfg["rwf_eps"] ** 2)
    q = obs.residual_amp.to(physics.cdtype) * smooth_direction
    return physics.field_adjoint(q), {}


def itwf_gradient(obs, physics, state, cfg, generator):
    del state
    mask = _twf_field_band_mask(obs, cfg) & _twf_residual_mask(obs, cfg["itwf_alpha"], cfg)
    if generator is None:
        sample = torch.rand_like(obs.residual_int)
    else:
        sample = torch.rand(obs.residual_int.shape, dtype=obs.residual_int.dtype, device=obs.residual_int.device, generator=generator)
    sample = (sample < cfg["itwf_keep_prob"]).to(obs.residual_int.dtype) / max(cfg["itwf_keep_prob"], 1e-8)
    q = mask.to(obs.abs_u.dtype) * sample * obs.residual_int
    q = q.to(physics.cdtype) * _inv_conj(obs.u, cfg["eps"])
    return physics.field_adjoint(q), {}


def prime_gradient(obs, physics, state, cfg, generator):
    del generator
    weights = obs.abs_u / (obs.abs_u + cfg["prime_beta"])
    q = weights.to(physics.cdtype) * obs.residual_int.to(physics.cdtype) * obs.u
    grad = _normalize_intensity_gradient(physics.field_adjoint(q), obs)
    h_scalar = (weights * obs.abs_u.square()).mean(dim=(1, 2, 3), keepdim=True).reshape(-1, 1).clamp_min(cfg["prime_eps"])
    state["last_h_scalar"] = h_scalar
    return grad / h_scalar, state


METHODS: Dict[str, MethodFn] = {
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
    "twf": {"twf_alpha_h": [2.0, 3.0, 4.0, 5.0, 6.0, 8.0]},
    "median-twf": {"median_twf_alpha": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]},
    "taf": {"taf_alpha": [0.05, 0.1, 0.2, 0.35, 0.5]},
    "raf": {
        "taf_alpha": [0.05, 0.1, 0.2, 0.35],
        "raf_beta": [0.1, 0.3, 0.5, 1.0, 2.0],
    },
    "rwf": {"rwf_eps": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]},
    "itwf": {
        "itwf_alpha": [2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
        "itwf_keep_prob": [0.1, 0.2, 0.3, 0.5, 0.8],
    },
    "prime": {
        "prime_beta": [0.05, 0.1, 0.3, 0.5, 1.0, 2.0],
        "prime_eps": [1e-4, 1e-3, 1e-2],
    },
}


def euclidean_update(x: torch.Tensor, grad: torch.Tensor, lr: float, cfg: Dict[str, float]) -> torch.Tensor:
    del cfg
    return x - lr * grad


def unit_modulus_projected_update(x: torch.Tensor, grad: torch.Tensor, lr: float, cfg: Dict[str, float]) -> torch.Tensor:
    return _project_unit_modulus(x - lr * grad, cfg["eps"])


def phase_tangent_update(x: torch.Tensor, grad: torch.Tensor, lr: float, cfg: Dict[str, float]) -> torch.Tensor:
    phase = wrap_to_pi(torch.angle(x) - lr * (grad * x.conj()).imag)
    return torch.exp(1j * phase.to(x.dtype))


UPDATES: Dict[str, UpdateFn] = {
    "euclidean": euclidean_update,
    "unit_modulus_projected": unit_modulus_projected_update,
    "phase_tangent": phase_tangent_update,
}


def _build_initial_guess(
    y: torch.Tensor,
    physics: ReviewCodedDiffractionPhysics,
    init_name: str,
    seed: int,
    dtype,
    cdtype,
    project_init: bool,
    cfg: Dict[str, float],
    update_rule: str,
    init_power_iters: int,
) -> torch.Tensor:
    eps = cfg["eps"]
    bsz, _, n, _ = y.shape
    if init_name == "spectral":
        x0 = physics.spectral_init(y)
        if x0 is None:
            warnings.warn(
                "DeepInverse spectral init unavailable; using manual power spectral init.",
                RuntimeWarning,
            )
            x0 = _spectral_power_init(y, physics, init_power_iters, seed, eps)
        return _project_unit_modulus(x0, eps) if project_init and update_rule != "euclidean" else x0
    if init_name == "truncated_spectral":
        x0 = _truncated_spectral_init(y, physics, seed, cfg, init_power_iters)
        return _project_unit_modulus(x0, eps) if project_init and update_rule != "euclidean" else x0
    if init_name == "alternating_projection":
        x0 = _alternating_projection_init(y, physics, init_power_iters, seed, eps)
        return _project_unit_modulus(x0, eps) if project_init and update_rule != "euclidean" else x0
    if init_name == "taf_warm":
        x0 = _taf_warm_init(y, physics, seed, cfg, init_power_iters)
        return _project_unit_modulus(x0, eps) if project_init and update_rule != "euclidean" else x0
    if init_name == "taf_ones_warm":
        x0 = _taf_ones_warm_init(y, physics, seed, cfg, init_power_iters)
        return _project_unit_modulus(x0, eps) if project_init and update_rule != "euclidean" else x0
    if init_name == "truncated_spectral_taf_warm":
        x0 = _truncated_spectral_taf_warm_init(y, physics, seed, cfg, init_power_iters)
        return _project_unit_modulus(x0, eps) if project_init and update_rule != "euclidean" else x0
    if init_name == "random_unit":
        return _random_unit_complex(bsz, n * n, dtype, cdtype, y.device, _make_generator(seed, y.device))
    if init_name == "ones":
        return torch.ones((bsz, n * n), dtype=cdtype, device=y.device)
    raise ValueError(f"Unknown init: {init_name}")


def _loss_from_obs(obs: Observation) -> float:
    return float((0.5 * obs.residual_int.square().mean()).item())


def _apply_stabilized_step(
    x: torch.Tensor,
    obs: Observation,
    y: torch.Tensor,
    physics: ReviewCodedDiffractionPhysics,
    method_name: str,
    grad: torch.Tensor,
    update_fn: UpdateFn,
    run_cfg: MethodRunConfig,
) -> Tuple[torch.Tensor, Observation]:
    cfg = run_cfg.method_cfg
    if method_name not in STABILIZED_INTENSITY_METHODS:
        x_next = update_fn(x, grad, run_cfg.lr, cfg)
        return x_next, physics.observe(x_next, y, cfg["eps"])

    current_loss = _loss_from_obs(obs)
    best_candidate: Optional[Tuple[torch.Tensor, Observation, float]] = None
    trial_lr = run_cfg.lr

    for _ in range(STABILIZED_BACKTRACK_MAX_STEPS):
        x_trial = update_fn(x, grad, trial_lr, cfg)
        obs_trial = physics.observe(x_trial, y, cfg["eps"])
        trial_loss = _loss_from_obs(obs_trial)

        if math.isfinite(trial_loss):
            if best_candidate is None or trial_loss < best_candidate[2]:
                best_candidate = (x_trial, obs_trial, trial_loss)
            if trial_loss <= current_loss + 1e-12:
                return x_trial, obs_trial

        trial_lr *= STABILIZED_BACKTRACK_SHRINK

    if best_candidate is not None and best_candidate[2] <= (STABILIZED_BACKTRACK_RELAXATION * current_loss) + 1e-12:
        return best_candidate[0], best_candidate[1]

    return x, obs


def _method_cfg_from_args(args: argparse.Namespace) -> Dict[str, float]:
    return {
        "eps": args.eps,
        "init_truncated_p": args.init_truncated_p,
        "init_truncated_kernel_size": args.init_truncated_kernel_size,
        "init_truncated_sigma": args.init_truncated_sigma,
        "twf_alpha_h": args.twf_alpha_h,
        "twf_z_lb": args.twf_z_lb,
        "twf_z_ub": args.twf_z_ub,
        "median_twf_alpha": args.median_twf_alpha,
        "taf_alpha": args.taf_alpha,
        "raf_beta": args.raf_beta,
        "raf_use_mask": float(args.raf_use_mask),
        "rwf_eps": args.rwf_eps,
        "itwf_alpha": args.itwf_alpha,
        "itwf_keep_prob": args.itwf_keep_prob,
        "prime_beta": args.prime_beta,
        "prime_eps": args.prime_eps,
    }


def _merge_method_cfg(base_cfg: Dict[str, float], override_cfg: Optional[Dict[str, float]]) -> Dict[str, float]:
    cfg = dict(base_cfg)
    if override_cfg:
        cfg.update({k: float(v) for k, v in override_cfg.items()})
    if "twf_alpha_h" not in cfg and "twf_alpha" in cfg:
        cfg["twf_alpha_h"] = cfg["twf_alpha"]
    return cfg


def _default_run_cfg_overrides_for_snr(snr_db: float) -> Dict[str, Dict[str, object]]:
    return METHOD_DEFAULT_RUN_CFG_OVERRIDES_INF if math.isinf(float(snr_db)) else METHOD_DEFAULT_RUN_CFG_OVERRIDES_NOISY


def _default_run_cfg(method_name: str, args: argparse.Namespace, base_cfg: Dict[str, float]) -> MethodRunConfig:
    method_override = _default_run_cfg_overrides_for_snr(args.snr_db).get(method_name, {})
    method_cfg = _merge_method_cfg(base_cfg, method_override.get("method_cfg"))
    return MethodRunConfig(
        iters=int(method_override.get("iters", args.recon_iters)),
        lr=float(method_override.get("lr", args.recon_lr)),
        method_cfg=method_cfg,
        update_rule=str(method_override.get("update_rule", args.update_rule)),
        init_name=str(method_override.get("init_name", args.x_init)),
        project_init=bool(method_override.get("project_init", args.project_init)),
        init_power_iters=int(method_override.get("init_power_iters", args.init_power_iters)),
    )


def _load_method_overrides(path: Optional[str]) -> Tuple[Optional[Path], Dict[str, MethodRunConfig]]:
    if not path:
        return None, {}
    config_path = Path(path)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    overrides: Dict[str, MethodRunConfig] = {}
    for method_name, blob in data.items():
        overrides[method_name] = MethodRunConfig(
            iters=int(blob["iters"]),
            lr=float(blob["lr"]),
            method_cfg={k: float(v) for k, v in blob.get("method_cfg", {}).items()},
            update_rule=blob.get("update_rule"),
            init_name=blob.get("init_name"),
            project_init=blob.get("project_init"),
            init_power_iters=blob.get("init_power_iters"),
        )
    return config_path, overrides


def _resolve_run_cfg(
    method_name: str,
    base_cfg: Dict[str, float],
    overrides: Dict[str, MethodRunConfig],
    args: argparse.Namespace,
) -> MethodRunConfig:
    default_run_cfg = _default_run_cfg(method_name, args, base_cfg)
    if method_name not in overrides:
        return default_run_cfg
    override = overrides[method_name]
    return MethodRunConfig(
        iters=override.iters,
        lr=override.lr,
        method_cfg=_merge_method_cfg(base_cfg, override.method_cfg),
        update_rule=override.update_rule or default_run_cfg.update_rule,
        init_name=override.init_name or default_run_cfg.init_name,
        project_init=default_run_cfg.project_init if override.project_init is None else bool(override.project_init),
        init_power_iters=default_run_cfg.init_power_iters if override.init_power_iters is None else int(override.init_power_iters),
    )


def _execution_search_presets(method_name: str, seed_cfg: MethodRunConfig) -> List[Tuple[str, str, bool]]:
    presets: List[Tuple[str, str, bool]] = []
    seen = set()

    def _append(update_rule: Optional[str], init_name: Optional[str], project_init: Optional[bool]) -> None:
        if update_rule is None or init_name is None or project_init is None:
            return
        key = (str(update_rule), str(init_name), bool(project_init))
        if key in seen:
            return
        seen.add(key)
        presets.append(key)

    _append(seed_cfg.update_rule, seed_cfg.init_name, seed_cfg.project_init)
    for preset in COMMON_EXECUTION_TUNING_PRESETS:
        _append(*preset)
    for preset in METHOD_EXTRA_EXECUTION_TUNING_PRESETS.get(method_name, []):
        _append(*preset)
    return presets


@torch.no_grad()
def build_fixed_measurement_dataset(
    physics: ReviewCodedDiffractionPhysics,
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
        yb = physics.measure(xb, snr_db=snr_db).to("cpu")
        y_batches.append(yb)

    y = torch.cat(y_batches, dim=0)
    return TensorDataset(x.contiguous(), y.contiguous())


def evaluate_method_on_fixed_measurements(
    physics: ReviewCodedDiffractionPhysics,
    dataset: TensorDataset,
    method_name: str,
    run_cfg: MethodRunConfig,
    args: argparse.Namespace,
    dtype,
    cdtype,
    seed: int,
) -> Dict[str, List[float]]:
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    psnr_sum = torch.zeros(run_cfg.iters + 1, dtype=torch.float64)
    loss_sum = torch.zeros(run_cfg.iters + 1, dtype=torch.float64)
    total_count = 0

    for batch_idx, (xb_cpu, yb_cpu) in enumerate(loader):
        xb = xb_cpu.to(device=physics.device, dtype=cdtype)
        yb = yb_cpu.to(device=physics.device, dtype=yb_cpu.dtype)
        _, history = reconstruct_with_history(
            y=yb,
            x_true=xb.reshape(xb.shape[0], -1),
            physics=physics,
            method_name=method_name,
            run_cfg=run_cfg,
            seed=seed + batch_idx,
            dtype=dtype,
            cdtype=cdtype,
        )
        weight = xb.shape[0]
        psnr_sum += torch.tensor(history["psnr"], dtype=torch.float64) * weight
        loss_sum += torch.tensor(history["loss"], dtype=torch.float64) * weight
        total_count += weight

    scale = float(max(total_count, 1))
    return {
        "iter": [float(i) for i in range(run_cfg.iters + 1)],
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


def reconstruct_with_history(
    y: torch.Tensor,
    x_true: torch.Tensor,
    physics: ReviewCodedDiffractionPhysics,
    method_name: str,
    run_cfg: MethodRunConfig,
    seed: int,
    dtype,
    cdtype,
) -> Tuple[torch.Tensor, Dict[str, List[float]]]:
    method_fn = METHODS[method_name]
    if run_cfg.update_rule is None or run_cfg.init_name is None or run_cfg.project_init is None or run_cfg.init_power_iters is None:
        raise ValueError(f"Incomplete run config for method {method_name}: {run_cfg}")
    update_rule = run_cfg.update_rule
    update_fn = UPDATES[update_rule]
    cfg = run_cfg.method_cfg
    x = _build_initial_guess(
        y,
        physics,
        run_cfg.init_name,
        seed,
        dtype,
        cdtype,
        bool(run_cfg.project_init),
        cfg,
        update_rule,
        int(run_cfg.init_power_iters),
    )
    rng = _make_generator(seed, y.device)
    state: Dict[str, torch.Tensor] = {}
    obs = physics.observe(x, y, cfg["eps"])
    history = {"iter": [0.0], "loss": [_loss_from_obs(obs)], "psnr": [float(global_phase_psnr(x, x_true, reduce="mean"))]}

    for step in range(1, run_cfg.iters + 1):
        grad, state = method_fn(obs, physics, state, cfg, rng)
        x, obs = _apply_stabilized_step(
            x=x,
            obs=obs,
            y=y,
            physics=physics,
            method_name=method_name,
            grad=grad,
            update_fn=update_fn,
            run_cfg=run_cfg,
        )
        history["iter"].append(float(step))
        history["loss"].append(_loss_from_obs(obs))
        history["psnr"].append(float(global_phase_psnr(x, x_true, reduce="mean")))

    return x, history


def reconstruct(
    y: torch.Tensor,
    physics: ReviewCodedDiffractionPhysics,
    method_name: str,
    run_cfg: MethodRunConfig,
    seed: int,
    dtype,
    cdtype,
) -> torch.Tensor:
    method_fn = METHODS[method_name]
    if run_cfg.update_rule is None or run_cfg.init_name is None or run_cfg.project_init is None or run_cfg.init_power_iters is None:
        raise ValueError(f"Incomplete run config for method {method_name}: {run_cfg}")
    update_rule = run_cfg.update_rule
    update_fn = UPDATES[update_rule]
    cfg = run_cfg.method_cfg
    x = _build_initial_guess(
        y,
        physics,
        run_cfg.init_name,
        seed,
        dtype,
        cdtype,
        bool(run_cfg.project_init),
        cfg,
        update_rule,
        int(run_cfg.init_power_iters),
    )
    rng = _make_generator(seed, y.device)
    state: Dict[str, torch.Tensor] = {}
    obs = physics.observe(x, y, cfg["eps"])
    for _ in range(run_cfg.iters):
        grad, state = method_fn(obs, physics, state, cfg, rng)
        x, obs = _apply_stabilized_step(
            x=x,
            obs=obs,
            y=y,
            physics=physics,
            method_name=method_name,
            grad=grad,
            update_fn=update_fn,
            run_cfg=run_cfg,
        )
    return x


def _write_summary_csv(summary_rows: List[Dict[str, float | str]], output_path: Path):
    fieldnames = [
        "method",
        "method_pretty",
        "update_rule",
        "init_name",
        "project_init",
        "final_psnr_db",
        "best_psnr_db",
        "iter_best_psnr",
        "selected_iters",
        "recon_lr",
        "final_loss",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)



def _write_curves_csv(curves: Dict[str, Dict[str, List[float]]], output_dir: Path):
    for method_name, history in curves.items():
        path = output_dir / f"curve_{method_name}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["iteration", "global_phase_psnr_db", "loss"])
            for it, psnr_val, loss_val in zip(history["iter"], history["psnr"], history["loss"]):
                writer.writerow([it, psnr_val, loss_val])


def _write_tuning_summary_csv(summary_rows: List[Dict[str, float | str]], output_path: Path):
    fieldnames = [
        "method",
        "method_pretty",
        "update_rule",
        "init_name",
        "project_init",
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
    best_configs_path: Path,
):
    best = summary_rows[0]
    lines = [
        "# Review Tuning Report",
        "",
        f"- Dataset: `{args.dataset}`",
        f"- Image size: `{args.n}x{args.n}`",
        f"- y1 snapshots: `{args.snap_y1}`",
        f"- Coded aperture design: `{args.coded_aperture_design}`",
        f"- Default update-rule seed: `{UPDATE_RULES[args.update_rule]}`",
        f"- Default initialization seed: `{args.x_init}`",
        f"- Phase mode: `{args.phase_mode}`",
        f"- Validation samples used for tuning: `{args.tune_samples}`",
        f"- Maximum iterations explored per trial: `{args.tune_max_iters}`",
        f"- Noise level (SNR): `{args.snr_db} dB`",
        "- Execution policy search: `enabled (per-method update/init sweep)`",
        "",
        "## Ranking by Best Validation PSNR",
        "",
        "| Rank | Method | Update | Init | Project Init | Best Val PSNR (dB) | Final Val PSNR (dB) | Selected Iters | Recon LR | Trials |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(summary_rows, start=1):
        lines.append(
            f"| {idx} | {row['method_pretty']} | {UPDATE_RULES[str(row['update_rule'])]} | "
            f"{row['init_name']} | {bool(row['project_init'])} | {float(row['best_val_psnr_db']):.4f} | "
            f"{float(row['final_val_psnr_db']):.4f} | {int(row['selected_iters'])} | "
            f"{float(row['recon_lr']):.3e} | {int(row['search_trials'])} |"
        )

    lines.extend(
        [
            "",
            "## Best Tuned Method",
            "",
            f"- Method: **{best['method_pretty']}**",
            f"- Update rule: `{UPDATE_RULES[str(best['update_rule'])]}`",
            f"- Initialization: `{best['init_name']}`",
            f"- Project init: `{bool(best['project_init'])}`",
            f"- Best validation PSNR: **{float(best['best_val_psnr_db']):.4f} dB**",
            f"- Selected iterations: `{int(best['selected_iters'])}`",
            f"- Reconstruction LR: `{float(best['recon_lr']):.3e}`",
            f"- Tuned config: `{best['config_json']}`",
            "",
            "## Artifacts",
            "",
            f"- Summary CSV: `{(output_dir / 'tuning_summary.csv').as_posix()}`",
            f"- Curves CSV: `curve_<method>.csv`",
            f"- Best configs JSON: `{best_configs_path.as_posix()}`",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def tune_review_methods(
    physics: ReviewCodedDiffractionPhysics,
    val_x: torch.Tensor,
    method_names: List[str],
    seed_run_cfgs: Dict[str, MethodRunConfig],
    args: argparse.Namespace,
    dtype,
    cdtype,
) -> Tuple[List[Dict[str, float | str]], Dict[str, MethodRunConfig], Path, Path]:
    val_count = min(args.tune_samples, val_x.shape[0])
    x_val = val_x[:val_count].contiguous()
    val_dataset = build_fixed_measurement_dataset(
        physics=physics,
        x=x_val,
        snr_db=args.snr_db,
        batch_size=args.batch_size,
        device=physics.device,
        cdtype=cdtype,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.results_dir) / f"review_tuning_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, float | str]] = []
    tuned_run_cfgs: Dict[str, MethodRunConfig] = {}
    curves: Dict[str, Dict[str, List[float]]] = {}

    for method_idx, method_name in enumerate(method_names):
        seed_cfg = seed_run_cfgs[method_name]
        if seed_cfg.update_rule is None or seed_cfg.init_name is None or seed_cfg.project_init is None or seed_cfg.init_power_iters is None:
            raise ValueError(f"Incomplete seed run config for method {method_name}: {seed_cfg}")
        lr_candidates = _method_lr_candidates(method_name, seed_cfg.lr, args.tune_lr_grid)
        tune_seed = args.seed + 10000 * method_idx
        candidates = _iter_tuning_candidates(method_name, seed_cfg.method_cfg, lr_candidates)
        best_row: Optional[Dict[str, float | str]] = None
        best_history: Optional[Dict[str, List[float]]] = None
        best_run_cfg: Optional[MethodRunConfig] = None
        total_trials = 0

        pbar = tqdm(candidates, desc=f"Review tuning cfg ({METHOD_PRETTY_NAMES[method_name]})", leave=False)
        for candidate in pbar:
            total_trials += 1
            trial_run_cfg = MethodRunConfig(
                iters=args.tune_max_iters,
                lr=float(candidate["lr"]),
                method_cfg=dict(candidate["method_cfg"]),
                update_rule=seed_cfg.update_rule,
                init_name=seed_cfg.init_name,
                project_init=seed_cfg.project_init,
                init_power_iters=seed_cfg.init_power_iters,
            )
            history = evaluate_method_on_fixed_measurements(
                physics=physics,
                dataset=val_dataset,
                method_name=method_name,
                run_cfg=trial_run_cfg,
                args=args,
                dtype=dtype,
                cdtype=cdtype,
                seed=tune_seed,
            )
            best_idx = max(range(len(history["psnr"])), key=lambda i: history["psnr"][i])
            row: Dict[str, float | str] = {
                "method": method_name,
                "method_pretty": METHOD_PRETTY_NAMES[method_name],
                "update_rule": str(trial_run_cfg.update_rule),
                "init_name": str(trial_run_cfg.init_name),
                "project_init": bool(trial_run_cfg.project_init),
                "best_val_psnr_db": history["psnr"][best_idx],
                "final_val_psnr_db": history["psnr"][-1],
                "selected_iters": int(history["iter"][best_idx]),
                "recon_lr": trial_run_cfg.lr,
                "final_loss": history["loss"][-1],
                "config_json": json.dumps(
                    _serialize_run_cfg(
                        MethodRunConfig(
                            iters=int(history["iter"][best_idx]),
                            lr=trial_run_cfg.lr,
                            method_cfg=dict(trial_run_cfg.method_cfg),
                            update_rule=trial_run_cfg.update_rule,
                            init_name=trial_run_cfg.init_name,
                            project_init=trial_run_cfg.project_init,
                            init_power_iters=trial_run_cfg.init_power_iters,
                        )
                    ),
                    sort_keys=True,
                ),
                "search_trials": 0,
            }
            if _is_better_tuning_result(row, best_row):
                best_row = row
                best_history = history
                best_run_cfg = MethodRunConfig(
                    iters=int(history["iter"][best_idx]),
                    lr=trial_run_cfg.lr,
                    method_cfg=dict(trial_run_cfg.method_cfg),
                    update_rule=trial_run_cfg.update_rule,
                    init_name=trial_run_cfg.init_name,
                    project_init=trial_run_cfg.project_init,
                    init_power_iters=trial_run_cfg.init_power_iters,
                )

            pbar.set_postfix(
                psnr=f"{float(row['best_val_psnr_db']):.2f}",
                iter=int(row["selected_iters"]),
                lr=f"{trial_run_cfg.lr:.1e}",
                update=str(trial_run_cfg.update_rule),
            )

        if best_row is None or best_history is None or best_run_cfg is None:
            raise RuntimeError(f"No tuning result produced for method {method_name}.")

        execution_trials: List[MethodRunConfig] = []
        seen_exec_trials = set()
        for update_rule, init_name, project_init in _execution_search_presets(method_name, seed_cfg):
            for lr in lr_candidates:
                key = (update_rule, init_name, bool(project_init), f"{float(lr):.12g}")
                if key in seen_exec_trials:
                    continue
                seen_exec_trials.add(key)
                execution_trials.append(
                    MethodRunConfig(
                        iters=args.tune_max_iters,
                        lr=float(lr),
                        method_cfg=dict(best_run_cfg.method_cfg),
                        update_rule=update_rule,
                        init_name=init_name,
                        project_init=project_init,
                        init_power_iters=best_run_cfg.init_power_iters,
                    )
                )

        exec_pbar = tqdm(execution_trials, desc=f"Review tuning exec ({METHOD_PRETTY_NAMES[method_name]})", leave=False)
        for trial_run_cfg in exec_pbar:
            total_trials += 1
            history = evaluate_method_on_fixed_measurements(
                physics=physics,
                dataset=val_dataset,
                method_name=method_name,
                run_cfg=trial_run_cfg,
                args=args,
                dtype=dtype,
                cdtype=cdtype,
                seed=tune_seed,
            )
            best_idx = max(range(len(history["psnr"])), key=lambda i: history["psnr"][i])
            row = {
                "method": method_name,
                "method_pretty": METHOD_PRETTY_NAMES[method_name],
                "update_rule": str(trial_run_cfg.update_rule),
                "init_name": str(trial_run_cfg.init_name),
                "project_init": bool(trial_run_cfg.project_init),
                "best_val_psnr_db": history["psnr"][best_idx],
                "final_val_psnr_db": history["psnr"][-1],
                "selected_iters": int(history["iter"][best_idx]),
                "recon_lr": trial_run_cfg.lr,
                "final_loss": history["loss"][-1],
                "config_json": json.dumps(
                    _serialize_run_cfg(
                        MethodRunConfig(
                            iters=int(history["iter"][best_idx]),
                            lr=trial_run_cfg.lr,
                            method_cfg=dict(trial_run_cfg.method_cfg),
                            update_rule=trial_run_cfg.update_rule,
                            init_name=trial_run_cfg.init_name,
                            project_init=trial_run_cfg.project_init,
                            init_power_iters=trial_run_cfg.init_power_iters,
                        )
                    ),
                    sort_keys=True,
                ),
                "search_trials": 0,
            }
            if _is_better_tuning_result(row, best_row):
                best_row = row
                best_history = history
                best_run_cfg = MethodRunConfig(
                    iters=int(history["iter"][best_idx]),
                    lr=trial_run_cfg.lr,
                    method_cfg=dict(trial_run_cfg.method_cfg),
                    update_rule=trial_run_cfg.update_rule,
                    init_name=trial_run_cfg.init_name,
                    project_init=trial_run_cfg.project_init,
                    init_power_iters=trial_run_cfg.init_power_iters,
                )

            exec_pbar.set_postfix(
                psnr=f"{float(row['best_val_psnr_db']):.2f}",
                iter=int(row["selected_iters"]),
                init=str(trial_run_cfg.init_name),
                update=str(trial_run_cfg.update_rule),
            )

        best_row["search_trials"] = total_trials
        summary_rows.append(best_row)
        tuned_run_cfgs[method_name] = best_run_cfg
        curves[method_name] = best_history

    summary_rows.sort(key=lambda row: float(row["best_val_psnr_db"]), reverse=True)
    _write_curves_csv(curves, output_dir)
    _write_tuning_summary_csv(summary_rows, output_dir / "tuning_summary.csv")

    best_configs_path = output_dir / "best_method_configs.json"
    best_configs_blob = {
        method_name: _serialize_run_cfg(run_cfg)
        for method_name, run_cfg in tuned_run_cfgs.items()
    }
    best_configs_path.write_text(
        json.dumps(best_configs_blob, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_tuning_report(
        output_path=output_dir / "tuning_report.md",
        summary_rows=summary_rows,
        args=args,
        output_dir=output_dir,
        best_configs_path=best_configs_path,
    )
    return summary_rows, tuned_run_cfgs, output_dir, best_configs_path


def _write_report(output_path: Path, summary_rows: List[Dict[str, float | str]], args: argparse.Namespace, method_overrides_path: Optional[Path]):
    lines = [
        "# Review Reconstruction Methods Benchmark",
        "",
        f"- Default update-rule seed: `{UPDATE_RULES[args.update_rule]}`",
        f"- Default initialization seed: `{args.x_init}`",
        f"- Phase mode: `{args.phase_mode}`",
        f"- Normalize operator: `{args.normalize_operator}`",
        f"- Noise level (SNR): `{args.snr_db} dB`",
        f"- Method overrides JSON: `{method_overrides_path.as_posix()}`" if method_overrides_path is not None else "- Method overrides JSON: `None`",
        "",
        "| Rank | Method | Update | Init | Project Init | Final PSNR (dB) | Best PSNR (dB) | Iter@Best | Selected Iters | Recon LR | Final Loss |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(summary_rows, start=1):
        lines.append(
            f"| {rank} | {row['method_pretty']} | {UPDATE_RULES[str(row['update_rule'])]} | {row['init_name']} | "
            f"{bool(row['project_init'])} | {float(row['final_psnr_db']):.4f} | "
            f"{float(row['best_psnr_db']):.4f} | {float(row['iter_best_psnr']):.0f} | "
            f"{int(row['selected_iters'])} | {float(row['recon_lr']):.3e} | {float(row['final_loss']):.6e} |"
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_comparison(
    physics: ReviewCodedDiffractionPhysics,
    test_x: torch.Tensor,
    method_names: List[str],
    run_cfgs: Dict[str, MethodRunConfig],
    args: argparse.Namespace,
    dtype,
    cdtype,
    method_overrides_path: Optional[Path],
) -> Tuple[List[Dict[str, float | str]], Path]:
    curve_count = min(args.curve_samples, test_x.shape[0])
    x_curve = test_x[:curve_count].to(device=physics.device, dtype=cdtype)
    y_curve = physics.measure(x_curve, snr_db=args.snr_db)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.results_dir) / f"review_run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    curves: Dict[str, Dict[str, List[float]]] = {}
    for idx, method_name in enumerate(method_names):
        run_cfg = run_cfgs[method_name]
        if run_cfg.update_rule is None:
            raise ValueError(f"Incomplete run config for comparison: {method_name} -> {run_cfg}")
        print(
            f"Running {METHOD_PRETTY_NAMES[method_name]} with "
            f"{UPDATE_RULES[run_cfg.update_rule]} update and init={run_cfg.init_name}..."
        )
        _, history = reconstruct_with_history(
            y=y_curve,
            x_true=x_curve.reshape(curve_count, args.n * args.n),
            physics=physics,
            method_name=method_name,
            run_cfg=run_cfg,
            seed=args.seed + idx,
            dtype=dtype,
            cdtype=cdtype,
        )
        curves[method_name] = history

    summary_rows: List[Dict[str, float | str]] = []
    for method_name, history in curves.items():
        best_idx = max(range(len(history["psnr"])), key=lambda i: history["psnr"][i])
        summary_rows.append(
            {
                "method": method_name,
                "method_pretty": METHOD_PRETTY_NAMES[method_name],
                "update_rule": str(run_cfgs[method_name].update_rule),
                "init_name": str(run_cfgs[method_name].init_name),
                "project_init": bool(run_cfgs[method_name].project_init),
                "final_psnr_db": history["psnr"][-1],
                "best_psnr_db": history["psnr"][best_idx],
                "iter_best_psnr": history["iter"][best_idx],
                "selected_iters": run_cfgs[method_name].iters,
                "recon_lr": run_cfgs[method_name].lr,
                "final_loss": history["loss"][-1],
            }
        )
    summary_rows.sort(key=lambda row: float(row["final_psnr_db"]), reverse=True)

    _write_curves_csv(curves, output_dir)
    _write_summary_csv(summary_rows, output_dir / "summary.csv")
    _write_report(output_dir / "report.md", summary_rows, args, method_overrides_path)
    return summary_rows, output_dir


def evaluate_full_test(
    physics: ReviewCodedDiffractionPhysics,
    test_x: torch.Tensor,
    method_names: List[str],
    run_cfgs: Dict[str, MethodRunConfig],
    args: argparse.Namespace,
    dtype,
    cdtype,
) -> Tuple[List[Dict[str, float | str]], Path]:
    test_dataset = build_fixed_measurement_dataset(
        physics=physics,
        x=test_x,
        snr_db=args.snr_db,
        batch_size=args.batch_size,
        device=physics.device,
        cdtype=cdtype,
    )
    test_dl = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.results_dir) / f"review_full_test_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, float | str]] = []
    for method_idx, method_name in enumerate(method_names):
        total_psnr = 0.0
        total_count = 0
        pbar = tqdm(test_dl, desc=f"Full test ({METHOD_PRETTY_NAMES[method_name]})", leave=False)
        for batch_idx, (xb_cpu, yb_cpu) in enumerate(pbar):
            xb = xb_cpu.to(device=physics.device, dtype=cdtype)
            y = yb_cpu.to(device=physics.device, dtype=yb_cpu.dtype)
            xh = reconstruct(
                y=y,
                physics=physics,
                method_name=method_name,
                run_cfg=run_cfgs[method_name],
                seed=args.seed + 1000 * (method_idx + 1) + batch_idx,
                dtype=dtype,
                cdtype=cdtype,
            )
            bsz = xb.shape[0]
            psnr_batch = float(global_phase_psnr(xh, xb.reshape(bsz, args.n * args.n), reduce="mean"))
            total_psnr += psnr_batch * bsz
            total_count += bsz
            pbar.set_postfix(psnr=f"{psnr_batch:.2f}")
        rows.append(
            {
                "method": method_name,
                "method_pretty": METHOD_PRETTY_NAMES[method_name],
                "update_rule": str(run_cfgs[method_name].update_rule),
                "init_name": str(run_cfgs[method_name].init_name),
                "project_init": bool(run_cfgs[method_name].project_init),
                "avg_psnr_db": total_psnr / max(total_count, 1),
                "iters": run_cfgs[method_name].iters,
                "recon_lr": run_cfgs[method_name].lr,
            }
        )
    rows.sort(key=lambda row: float(row["avg_psnr_db"]), reverse=True)

    with (output_dir / "full_test_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "method_pretty",
                "update_rule",
                "init_name",
                "project_init",
                "avg_psnr_db",
                "iters",
                "recon_lr",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return rows, output_dir


def _prepare_masks(args: argparse.Namespace, dtype, cdtype, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device=device)
    g.manual_seed(args.seed)
    if args.coded_aperture_design == "fisher":
        basis = dct2_lowfreq_basis(args.n, args.kx, args.ky, dtype, device)
        c1_init = gen_mask_from_basis(basis, g, args.n, args.snap_y1, dtype).to(device=device, dtype=dtype)
        if args.use_fisher_design:
            _, _, _, _, _, _, _, trainloader, _ = get_dataset(
                args.dataset,
                args.data_dir,
                args.batch_size,
                (args.n, args.n),
                validation_size=0.1,
                complexify=True,
                force_gray=True,
                phase_mode=args.phase_mode,
            )
            train_x = collect_phase_only_from_loader(trainloader, args.n_train, "cpu", cdtype)
            return fisher_update_c1_dataset(c1_init, train_x, steps=args.fisher_steps, lr=args.fisher_lr, sigma=args.fisher_smooth, batch_size=args.batch_size).to(device=device, dtype=dtype)
        return c1_init
    if args.coded_aperture_design == "random_dct":
        basis = dct2_lowfreq_basis(args.n, args.kx, args.ky, dtype, device)
        return gen_mask_from_basis(basis, g, args.n, args.snap_y1, dtype).to(device=device, dtype=dtype)
    if args.coded_aperture_design == "random_gaussian":
        return gen_random_gaussian_masks(g, args.n, args.snap_y1, dtype, device).to(device=device, dtype=dtype)
    raise ValueError(f"Unknown coded-aperture design: {args.coded_aperture_design}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Review runner for modular phase retrieval methods.")
    parser.add_argument("--dataset", type=str, default="STL10", choices=["STL10"])
    parser.add_argument("--n", type=int, default=96)
    parser.add_argument("--snap-y1", type=int, default=6)
    parser.add_argument("--coded-aperture-design", type=str, default="random_gaussian", choices=["fisher", "random_dct", "random_gaussian"])
    parser.add_argument("--use-fisher-design", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--normalize-operator", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kx", type=int, default=8)
    parser.add_argument("--ky", type=int, default=8)
    parser.add_argument("--fisher-steps", type=int, default=120)
    parser.add_argument("--fisher-lr", type=float, default=0.05)
    parser.add_argument("--fisher-smooth", type=float, default=0.8)
    parser.add_argument("--methods", nargs="+", default=_default_method_list(), choices=sorted(METHODS.keys()))
    parser.add_argument("--update-rule", type=str, default="unit_modulus_projected", choices=sorted(UPDATES.keys()))
    parser.add_argument(
        "--x-init",
        type=str,
        default="truncated_spectral",
        choices=["spectral", "truncated_spectral", "alternating_projection", "taf_warm", "taf_ones_warm", "truncated_spectral_taf_warm", "ones", "random_unit"],
    )
    parser.add_argument("--project-init", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--recon-iters", type=int, default=200)
    parser.add_argument("--recon-lr", type=float, default=3e-1)
    parser.add_argument("--curve-samples", type=int, default=512)
    parser.add_argument("--run-tuning",action=argparse.BooleanOptionalAction, default=True, help="Run validation tuning before comparison/full-test to maximize per-method performance.",)
    parser.add_argument("--run-comparison", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-full-test", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--method-overrides-json", type=str, default=None)
    parser.add_argument("--snr-db", type=float, default=30.0, help="Intensity-domain SNR in dB; use finite values to enable noisy measurements.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-train", type=int, default=20000)
    parser.add_argument("--n-test", type=int, default=5000)
    parser.add_argument("--tune-samples", type=int, default=512)
    parser.add_argument("--tune-max-iters", type=int, default=200)
    parser.add_argument("--tune-lr-grid",nargs="+", type=float, default=[1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0],)
    parser.add_argument("--phase-mode", type=str, default="signed_pi", choices=["signed_pi", "zero_to_2pi", "unit_interval"])
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-truncated-p", type=float, default=3.0)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=3)
    parser.add_argument("--init-truncated-sigma", type=float, default=1.0)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--results-dir", type=str, default="./results/reconstruction_methods_review")
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--twf-alpha-h", type=float, default=5.0)
    parser.add_argument("--twf-z-lb", type=float, default=0.3)
    parser.add_argument("--twf-z-ub", type=float, default=5.0)
    parser.add_argument("--median-twf-alpha", type=float, default=3.0)
    parser.add_argument("--taf-alpha", type=float, default=0.2)
    parser.add_argument("--raf-beta", type=float, default=0.5)
    parser.add_argument("--raf-use-mask", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--rwf-eps", type=float, default=1e-3)
    parser.add_argument("--itwf-alpha", type=float, default=5.0)
    parser.add_argument("--itwf-keep-prob", type=float, default=0.2)
    parser.add_argument("--prime-beta", type=float, default=0.5)
    parser.add_argument("--prime-eps", type=float, default=1e-3)
    return parser


def main(args: argparse.Namespace):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype, cdtype = get_dtypes(args.precision)

    _, _, _, _, _, _, testloader, _, valloader = get_dataset(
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

    c1 = _prepare_masks(args, dtype, cdtype, device)
    physics = ReviewCodedDiffractionPhysics(c1, dtype, cdtype, device, normalize_operator=args.normalize_operator)

    method_overrides_path, overrides = _load_method_overrides(args.method_overrides_json)
    base_cfg = _method_cfg_from_args(args)
    run_cfgs = {
        name: _resolve_run_cfg(name, base_cfg, overrides, args)
        for name in args.methods
    }

    print(
        f"Update rule: {UPDATE_RULES[args.update_rule]} | Init: {args.x_init} | "
        f"Phase mode: {args.phase_mode} | Device: {device}"
    )

    if args.run_tuning:
        if val_x is None:
            raise RuntimeError("Validation data was not collected for tuning.")
        tuning_rows, run_cfgs, tuning_out_dir, tuned_json_path = tune_review_methods(
            physics=physics,
            val_x=val_x,
            method_names=args.methods,
            seed_run_cfgs=run_cfgs,
            args=args,
            dtype=dtype,
            cdtype=cdtype,
        )
        method_overrides_path = tuned_json_path
        print(f"Review tuning report: {(tuning_out_dir / 'tuning_report.md').as_posix()}")
        if tuning_rows:
            best = tuning_rows[0]
            print(
                f"Best tuned method on validation: {best['method_pretty']} "
                f"({float(best['best_val_psnr_db']):.4f} dB)"
            )

    if args.run_comparison:
        summary_rows, out_dir = run_comparison(
            physics,
            test_x,
            args.methods,
            run_cfgs,
            args,
            dtype,
            cdtype,
            method_overrides_path,
        )
        print(f"Review comparison report: {(out_dir / 'report.md').as_posix()}")
        if summary_rows:
            best = summary_rows[0]
            print(f"Best method on review curve set: {best['method_pretty']} ({float(best['final_psnr_db']):.4f} dB)")
    if args.run_full_test:
        rows, out_dir = evaluate_full_test(physics, test_x, args.methods, run_cfgs, args, dtype, cdtype)
        print(f"Review full-test summary: {(out_dir / 'full_test_summary.csv').as_posix()}")
        if rows:
            best = rows[0]
            print(f"Best method on full test: {best['method_pretty']} ({float(best['avg_psnr_db']):.4f} dB)")


if __name__ == "__main__":
    parser = build_argparser()
    main(parser.parse_args())
