"""Runtime switch of the object model used by the APR library (real-data evaluation only).

The APR library was trained on phase-only objects: every operator ends with a
unit-modulus projection, and the DRUNet/TV priors act on the phase. CXIDB-175
images an amplitude object (chrome on glass), so for this evaluation only we
replace, at runtime and without editing the library code,

* the unit-modulus projection by an object projection onto the set of physically valid objects,
  one of two object models (constraint sets):
    - "real_nonneg" (default): x -> support * e^{i phi} clip(Re(x e^{-i phi}), 0, a_max), with phi
      the global phase of x (re-estimated at every call). The chrome-on-glass object has flat phase
      on glass, so it is real and non-negative up to the global phase: the phase is known and the
      magnitude is unknown -- the counterpart of the paper's phase-only objects (known modulus,
      unknown phase), whose constraint set is the unit-modulus set;
    - "passive": x -> support * x * min(1, a_max / |x|) (magnitude bounded, phase free). This leaves
      two unknowns per pixel; reconstructions then fit the measured frame 2-3x better than the true
      object (real_data_theory_checks.py), i.e. the free phase absorbs noise and model errors;
* the phase prior representation by an amplitude representation that denoises
  |x| and keeps the phase of x.

The trained policy and all learned weights are unchanged. Call
`install(support, a_max, constraint)` after importing Agent.switcher (so that every library
module is loaded) and before running the switcher.
"""
from __future__ import annotations

import sys

import torch

import baselines.unrolled_common as unrolled_common
import blocks.solvers.common as solvers_common
import utils.prior_repr as prior_repr

CONSTRAINTS = ("real_nonneg", "passive")
_STATE: dict = {"support": None, "a_max": 1.0, "phase_stash": None, "constraint": "real_nonneg"}

_ORIGINALS = {
    "project_unit_modulus": solvers_common.project_unit_modulus,
    "stable_unit_projection": unrolled_common.stable_unit_projection,
    "complex_to_prior_representation": prior_repr.complex_to_prior_representation,
    "prior_representation_to_complex": prior_repr.prior_representation_to_complex,
}


def _real_nonnegative(x: torch.Tensor, eps: float) -> torch.Tensor:
    """e^{i phi} clip(Re(x e^{-i phi}), 0, a_max), phi = global phase of each image (angle of its sum)."""
    total = x.reshape(x.shape[0], -1).sum(dim=1).reshape(x.shape[0], *([1] * (x.ndim - 1)))
    phase = total / total.abs().clamp_min(eps)
    amp = (x * phase.conj()).real.clamp(0.0, _STATE["a_max"])
    return (amp * phase).to(x.dtype)


def _passive(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.clamp(_STATE["a_max"] / x.abs().clamp_min(eps), max=1.0)


def _passive_projection(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Projection onto the installed object model (name kept for compatibility), then the support."""
    out = _real_nonnegative(x, eps) if _STATE["constraint"] == "real_nonneg" else _passive(x, eps)
    support = _STATE["support"]
    if support is not None and out.shape[-1] == support.numel():
        out = out * support.to(device=out.device, dtype=out.real.dtype).reshape(1, -1)
    return out


def project_passive(x: torch.Tensor, eps: float) -> torch.Tensor:
    return _passive_projection(x, eps)


def stable_passive_projection(x: torch.Tensor, eps: float, detach_magnitude: bool = False) -> torch.Tensor:
    del detach_magnitude  # inference only
    return _passive_projection(x, eps)


def _init_projection(x: torch.Tensor, eps: float) -> torch.Tensor:
    return _passive_projection(x, eps)


def to_prior_representation(x: torch.Tensor, domain: str) -> torch.Tensor:
    """Amplitude representation: one channel |x|; the phase is stashed and restored afterwards."""
    side = int(round(x.shape[1] ** 0.5))
    x_img = x.reshape(x.shape[0], side, side)
    _STATE["phase_stash"] = torch.angle(x_img)
    return x_img.abs().unsqueeze(1).to(dtype=x.real.dtype)


def from_prior_representation(rep: torch.Tensor, domain: str, cdtype: torch.dtype) -> torch.Tensor:
    phase = _STATE["phase_stash"]
    amp = rep[:, 0].clamp_min(0.0)
    return (amp * torch.exp(1j * phase)).to(cdtype).reshape(rep.shape[0], -1)


_REPLACEMENTS = {
    "project_unit_modulus": project_passive,
    "_project_unit_modulus": _init_projection,
    "stable_unit_projection": stable_passive_projection,
    "complex_to_prior_representation": to_prior_representation,
    "prior_representation_to_complex": from_prior_representation,
}


def amplitude_psnr(x: torch.Tensor, x_true: torch.Tensor) -> float:
    """Batch-mean amplitude PSNR inside the reward support, after a least-squares complex scalar per sample.

    Replaces the wrapped-phase PSNR of the switcher's reward for amplitude objects (fine-tuning only).
    """
    support = _STATE.get("reward_support")
    if support is None:
        support = _STATE["support"]
    sel = support.to(x.device)
    e, r = x[:, sel], x_true[:, sel].to(x.dtype)
    alpha = (e.conj() * r).sum(dim=1, keepdim=True) / (e.abs().square().sum(dim=1, keepdim=True).clamp_min(1e-12))
    amp_e, amp_r = (alpha * e).abs(), r.abs()
    mse = (amp_e - amp_r).square().mean(dim=1).clamp_min(1e-12)
    peak = amp_r.amax(dim=1)
    return float((10.0 * torch.log10(peak.square() / mse)).mean())


def install_amplitude_reward(reward_support: torch.Tensor) -> None:
    """Use `amplitude_psnr` for the switcher's PSNR reward and observations."""
    import Agent.switcher as switcher_module

    _STATE["reward_support"] = reward_support.reshape(-1).bool()
    switcher_module.compute_global_phase_psnr = amplitude_psnr


def complex_psnr(x: torch.Tensor, x_true: torch.Tensor, peak: float = 1.0) -> float:
    """PSNR defined through V(x) = min_phi ||x - e^{i phi} x*||^2 (Section 4 of the paper), batch mean.

    Only the global phase is aligned (the phaseless ambiguity); the amplitude scale is fixed by the
    bare-glass units (peak = 1). Computed over the reward support.
    """
    support = _STATE.get("reward_support")
    if support is None:
        support = _STATE["support"]
    sel = support.to(x.device)
    e, r = x[:, sel], x_true[:, sel].to(x.dtype)
    inner = (r.conj() * e).sum(dim=1, keepdim=True)
    phase = inner / inner.abs().clamp_min(1e-12)
    mse = (e - phase * r).abs().square().mean(dim=1).clamp_min(1e-12)
    return float((10.0 * torch.log10(peak**2 / mse)).mean())


def complex_scaled_psnr(x: torch.Tensor, x_true: torch.Tensor, peak: float = 1.0) -> float:
    """PSNR through V_s(x) = min_{c in C} ||c x - x*||^2, batch mean.

    Same as `complex_psnr` with the unit-modulus factor e^{i phi} replaced by a complex scalar, so the
    overall brightness is fitted as in the evaluation (magnitude PSNR with a fitted scale). On the real
    data the absolute amplitude is only known through the calibration, and `complex_psnr` rewards
    getting it right at the expense of the structure (real_data_reward_check.py).
    """
    support = _STATE.get("reward_support")
    if support is None:
        support = _STATE["support"]
    sel = support.to(x.device)
    e, r = x[:, sel], x_true[:, sel].to(x.dtype)
    c = (e.conj() * r).sum(dim=1, keepdim=True) / e.abs().square().sum(dim=1, keepdim=True).clamp_min(1e-12)
    mse = (c * e - r).abs().square().mean(dim=1).clamp_min(1e-12)
    return float((10.0 * torch.log10(peak**2 / mse)).mean())


REWARDS = {"complex": complex_psnr, "complex_scaled": complex_scaled_psnr, "amplitude": amplitude_psnr}


def install_reward(kind: str, reward_support: torch.Tensor) -> None:
    """Reward PSNR for the switcher: "complex" (paper, through V), "complex_scaled" (V with a fitted
    complex scale) or "amplitude"."""
    import Agent.switcher as switcher_module

    _STATE["reward_support"] = reward_support.reshape(-1).bool()
    switcher_module.compute_global_phase_psnr = REWARDS[kind]


def install(support: torch.Tensor | None, a_max: float = 1.0, constraint: str | None = None) -> list[str]:
    """Patch every loaded library module. Returns the list of patched attributes.

    constraint: "real_nonneg" or "passive"; None keeps the current one (default "real_nonneg").
    """
    if constraint is not None:
        if constraint not in CONSTRAINTS:
            raise ValueError(f"Unknown object model {constraint!r}; choose from {CONSTRAINTS}.")
        _STATE["constraint"] = constraint
    _STATE["support"] = None if support is None else support.reshape(-1).bool()
    _STATE["a_max"] = float(a_max)
    patched = []
    for mod_name, module in list(sys.modules.items()):
        if module is None or not mod_name.startswith(("Agent", "blocks", "baselines", "utils", "core")):
            continue
        for attr, replacement in _REPLACEMENTS.items():
            current = getattr(module, attr, None)
            if current is None or current is replacement:
                continue
            is_original = current is _ORIGINALS.get(attr) or (
                attr == "_project_unit_modulus" and mod_name.startswith("blocks.init")
            )
            if is_original:
                setattr(module, attr, replacement)
                patched.append(f"{mod_name}.{attr}")
    return patched
