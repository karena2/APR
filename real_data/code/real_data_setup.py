"""Shared setup for running APR on CXIDB-175 (frozen evaluation and fine-tuning).

Everything that must be numerically identical between evaluation and fine-tuning
lives here:

* scalar calibration on *training* frames only (intensity scale, bare-glass
  transmission) and the operator normalization mean(A^H A) = 1 on the support;
* supports (scoring and projection), per-frame measurement normalization;
* a detector noise model var = a * I + b fitted on training frames;
* the APR agent built from the exact B12 training arguments;
* the truncated spectral initializer on the coarse object grid, and solver-head masking.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parents[1]
for _path in (ROOT, CODE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import Agent.runner as agent_runner  # noqa: E402
from Agent.controller import AgentController  # noqa: E402
from Agent.switcher import AgenticCDPSwitcher  # noqa: E402
from baselines.B12_agentic_selector import B12_DEFAULT_ARGS  # noqa: E402
from utils.common import get_dtypes  # noqa: E402

from real_data_common import (  # noqa: E402
    CALIB_DIR,
    downsample_mask,
    fourier_resample,
    load_calibrated_model,
    load_dataset,
    probe_support,
    reference_patch,
)
from real_data_operator import ProbeCDPOperator  # noqa: E402

CHECKPOINT = ROOT / "real_data" / "checkpoints" / "B12_controller.pt"


@dataclass
class RealSetup:
    model: object
    results: dict
    split: dict
    dataset: object
    probe0: np.ndarray
    background: np.ndarray
    n_det: int
    n_obj: int
    support_score: np.ndarray
    support_proj: np.ndarray
    glass_level: float
    tight_probe: torch.Tensor
    c2: float
    noise_gain: float
    noise_floor: float
    calib_info: dict = field(default_factory=dict)
    background_model: str = "subtract"

    def measured(self, idx: int, clip: bool | None = None) -> np.ndarray:
        """Background-subtracted pattern of scan frame `idx` in detector counts.

        clip=True: negative values set to zero (background-free library fidelities).
        clip=False: unclipped, so that y + b is the raw measurement (background-aware fidelities).
        """
        if clip is None:
            clip = self.background_model == "subtract"
        pattern = self.dataset.patterns[idx].detach().cpu().numpy().astype(np.float64)
        sub = pattern - self.background
        return np.clip(sub, 0.0, None) if clip else sub

    def reference(self, idx: int) -> np.ndarray:
        """Ptychographic reference of frame `idx` on the object grid, in bare-glass units."""
        return fourier_resample(reference_patch(self.model, self.dataset, idx), (self.n_obj, self.n_obj)) / self.glass_level

    def operator(self, dtype, cdtype, device, g2: float = 1.0, with_background: bool = False) -> ProbeCDPOperator:
        """Tight operator; with_background attaches the calibrated background in the same units as y."""
        op = ProbeCDPOperator(self.tight_probe, self.n_obj, dtype, cdtype, device)
        if with_background:
            b = torch.as_tensor(self.background / self.c2 * g2, dtype=dtype, device=device)
            op.background = b.reshape(1, 1, self.n_det, self.n_det)
        return op

    def normalize(self, counts: np.ndarray, units: str) -> tuple[np.ndarray, float]:
        """Counts -> tight-operator intensities; returns (y, g2), object amplitude scale is sqrt(g2)."""
        y_tight = counts / self.c2
        g2 = 1.0 / float(y_tight.mean()) if units == "intensity" else 1.0
        return y_tight * g2, g2


def prepare(calib_dir: Path = CALIB_DIR, obj_downsample: int = 2, n_scale_frames: int = 8, seed: int = 0,
            device: torch.device | str = "cuda", dtype=torch.float32, cdtype=torch.complex64,
            background_model: str = "subtract") -> RealSetup:
    """background_model: "subtract" (subtract and clip, as in the first frozen evaluation) or
    "additive" (unclipped data, background kept in the fidelity, as in cdtools)."""
    if background_model not in ("subtract", "additive"):
        raise ValueError(f"Unknown background model {background_model!r}")
    clip = background_model == "subtract"
    device = torch.device(device)
    rng = np.random.default_rng(seed)
    model, results, split = load_calibrated_model(calib_dir)
    dataset = load_dataset()
    probe = np.asarray(results["probe"])
    probe0 = probe[0] if probe.ndim == 3 else probe
    n_det = probe0.shape[0]
    n_obj = n_det // obj_downsample
    background = np.asarray(results["background"], dtype=np.float64)

    support_score = downsample_mask(probe_support(probe0), (n_obj, n_obj))
    support_hr_full = probe_support(probe0, rel_threshold=0.05, erode=0)
    support_proj = ~downsample_mask(~support_hr_full, (n_obj, n_obj))  # any() pooling keeps the aperture rim

    operator = ProbeCDPOperator(torch.as_tensor(probe0), n_obj, dtype, cdtype, device)

    def measured(idx: int) -> np.ndarray:
        pattern = dataset.patterns[idx].detach().cpu().numpy().astype(np.float64)
        sub = pattern - background
        return np.clip(sub, 0.0, None) if clip else sub

    # Scalar calibration on training frames only.
    scale_frames = rng.choice(split["train"], size=n_scale_frames, replace=False).tolist()
    num = den = 0.0
    glass, corrs, preds, meas_all = [], [], [], []
    for j in scale_frames:
        ref_j = fourier_resample(reference_patch(model, dataset, j), (n_obj, n_obj))
        x_j = torch.as_tensor(ref_j.reshape(1, -1), dtype=cdtype, device=device)
        pred = operator.intensity(x_j)[0, 0].detach().cpu().numpy().astype(np.float64)
        meas = measured(j)
        num += float(np.sum(pred * meas))
        den += float(np.sum(pred * pred))
        corrs.append(float(np.corrcoef(pred.ravel(), meas.ravel())[0, 1]))
        glass.append(float(np.percentile(np.abs(ref_j[support_score]), 95)))
        preds.append(pred)
        meas_all.append(meas)
    k = num / den
    glass_level = float(np.median(glass))
    operator.set_intensity_scale(k * glass_level**2)  # x in bare-glass units

    # Noise model in counts, var = a * I + b, fitted on binned residuals of the training frames.
    pred_c = np.concatenate([k * p.ravel() for p in preds])
    resid2 = np.concatenate([(m.ravel() - k * p.ravel()) ** 2 for p, m in zip(preds, meas_all)])
    edges = np.quantile(pred_c, np.linspace(0, 1, 41))
    centers, variances = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (pred_c >= lo) & (pred_c < hi)
        if sel.sum() > 100:
            centers.append(pred_c[sel].mean())
            variances.append(resid2[sel].mean())
    a, b = np.polyfit(np.array(centers), np.array(variances), 1)
    noise_gain, noise_floor = float(max(a, 1e-6)), float(max(b, 0.0))

    # Operator normalization: mean(A^H A) = 1 on the support (the speckled probe prevents A^H A = I).
    ones_support = torch.as_tensor(support_proj.reshape(1, -1), dtype=cdtype, device=device)
    aha = operator.field_adjoint(operator.field(ones_support)).real.reshape(n_obj, n_obj).cpu().numpy()
    c2 = float(aha[support_score].mean())
    tight_probe = operator.probe[0, 0] / c2**0.5
    aha_n = aha[support_score] / c2

    calib_info = {
        "scale_frames": scale_frames,
        "intensity_scale_k": k,
        "glass_transmission_ptycho_units": glass_level,
        "operator_vs_measurement_corr_mean": float(np.mean(corrs)),
        "operator_vs_measurement_corr_min": float(np.min(corrs)),
        "tightness_c2": c2,
        "AhA_on_support_p5": float(np.percentile(aha_n, 5)),
        "AhA_on_support_p95": float(np.percentile(aha_n, 95)),
        "noise_model_counts": {"gain_a": noise_gain, "floor_b": noise_floor},
        "background_model": background_model,
        "background_share_of_signal": float(background.sum() / np.mean([m.sum() + background.sum() for m in meas_all])),
    }
    setup = RealSetup(model, results, split, dataset, probe0, background, n_det, n_obj, support_score,
                      support_proj, glass_level, tight_probe, c2, noise_gain, noise_floor, calib_info)
    setup.background_model = background_model
    return setup


def build_agent(image_size: int, max_iters: int, seed: int, device: str, checkpoint: Path, save_dir: Path,
                extra_args: list[str] | None = None, solver_names: list[str] | None = None, load: bool = True):
    """APR agent with the exact B12 training arguments (overrides are appended, so they take precedence)."""
    argv = [
        *B12_DEFAULT_ARGS,
        "--num-masks", "1",
        "--image-size", str(image_size),
        "--max-iters", str(max_iters),
        "--seed", str(seed),
        "--device", device,
        "--checkpoint", str(checkpoint),
        "--save-dir", str(save_dir),
        "--stochastic-eval-actions",
        "--no-save-figures",
        "--eval-only",
        # Self-contained copy of the B12 learned Unrolled RAF action (identical to runs/baselines/B8A_unrolled_raf).
        "--learned-action-checkpoint", "real_data/checkpoints/B8A_unrolled_raf.pt",
        *(extra_args or []),
    ]
    runner_args = agent_runner.build_parser().parse_args(argv)
    dev = agent_runner.resolve_device(runner_args.device)
    dtype, cdtype = get_dtypes(runner_args.precision)
    cfg = agent_runner.build_config(runner_args, dev)
    agent_cfg = agent_runner.build_agent_config(runner_args)
    solvers = list(solver_names or runner_args.solver_portfolio)
    controller = AgentController(
        solver_names=solvers,
        likelihood_names=list(runner_args.likelihood_portfolio),
        prior_names=list(runner_args.prior_portfolio),
        hidden_dim=runner_args.hidden_dim,
        config=agent_cfg,
        device=dev,
    )
    switcher = AgenticCDPSwitcher(
        cfg=cfg,
        max_iter=runner_args.max_iters,
        controller=controller,
        rl_config=agent_cfg,
        solver_names=solvers,
        likelihood_names=list(runner_args.likelihood_portfolio),
        prior_names=list(runner_args.prior_portfolio),
        eps=runner_args.eps,
    )
    if load:
        from real_data_rpi_template import load_controller_weights

        load_controller_weights(controller, checkpoint, dev)
    return controller, switcher, cfg, agent_cfg, runner_args, dev, dtype, cdtype


def mask_solver_head(controller: AgentController, allowed: list[str]) -> None:
    """Restrict the policy to `allowed` solvers by masking logits (renormalized over them); weights unchanged."""
    unknown = set(allowed) - set(controller.solver_names)
    if unknown:
        raise ValueError(f"Unknown solvers {sorted(unknown)}; library is {controller.solver_names}")
    keep = torch.tensor([name in allowed for name in controller.solver_names])
    original_forward = controller.policy.forward

    def masked_forward(*args, **kwargs):
        out = original_forward(*args, **kwargs)
        logits = out["solver_logits"]
        out["solver_logits"] = logits.masked_fill(~keep.to(logits.device), float("-inf"))
        return out

    controller.policy.forward = masked_forward


def make_logprob_consistent(controller: AgentController) -> None:
    """Make the stored PPO log-probabilities match the ones recomputed in the update.

    AgentController._evaluate_actions clamps the Beta units to [beta_clip, 1 - beta_clip] before
    log_prob, whereas select_action scores the unclamped sample. When the policy pushes a control to
    the edge of its range, the two differ by orders of magnitude, the approximate KL explodes, and the
    KL early stop ends every PPO update after one minibatch. This wrapper clamps the units at sampling
    time, recomputes the physical controls from them, and rescores the action with _evaluate_actions,
    so that both sides use identical numbers. Core code is left unchanged.
    """
    original = controller.select_action
    cfg = controller.config
    eps = cfg.beta_clip
    ranges = {
        "step": ("step_size", cfg.step_size_min, cfg.step_size_max, cfg.log_step_size),
        "rho": ("rho", cfg.rho_min, cfg.rho_max, cfg.log_rho),
        "raar": ("raar_beta", cfg.raar_beta_min, cfg.raar_beta_max, False),
        "prior_strength": ("prior_strength", cfg.prior_strength_min, cfg.prior_strength_max, False),
    }

    def select_action(obs: torch.Tensor, deterministic: bool = False):
        action = original(obs, deterministic=deterministic)
        for unit_name, (phys_name, low, high, log_scale) in ranges.items():
            unit = action[f"{unit_name}_unit"].clamp(eps, 1.0 - eps)
            action[f"{unit_name}_unit"] = unit
            if not cfg.fixed_continuous_actions:
                action[phys_name] = controller._scale_unit(unit, low, high, log_scale)
        obs_in = obs.unsqueeze(0) if obs.dim() == 1 else obs
        logprob, _, _ = controller._evaluate_actions(
            obs_in, action["solver"].reshape(1), action["likelihood"].reshape(1), action["prior"].reshape(1),
            action["step_unit"].reshape(1), action["rho_unit"].reshape(1), action["raar_unit"].reshape(1),
            action["prior_strength_unit"].reshape(1),
        )
        action["logprob"] = logprob.reshape(())
        return action

    controller.select_action = select_action


def truncated_spectral_on_object_grid(y: torch.Tensor, operator: ProbeCDPOperator, cfg) -> torch.Tensor:
    """blocks.init.truncated_spectral on the coarse object grid (the library version assumes object = detector grid).

    Same weights, power iterations, Gaussian filtering, and amplitude-projection refinement; the initial
    amplitude scale is set by energy matching, ||A x||^2 = sum(y), because the passive projection does not
    fix |x| as the unit-modulus projection did.
    """
    import blocks.init.truncated_spectral as ts

    bsz, n, eps = y.shape[0], operator.n, float(cfg.eps)
    weights = ts._truncated_intensity_weights(y, float(cfg.init_truncated_spectral_alpha), eps)
    kernel = ts._gaussian_kernel2d(int(cfg.init_truncated_kernel_size), float(cfg.init_truncated_sigma), operator.dtype, y.device)
    x = ts._complex_randn((bsz, n * n), generator=ts._make_generator(int(cfg.seed), y.device),
                          dtype=operator.dtype, cdtype=operator.cdtype, device=y.device)
    x = ts._normalize_batch_vectors(x, eps)
    for _ in range(max(1, int(cfg.init_power_iters))):
        x = operator.field_adjoint(weights.to(operator.cdtype) * operator.field(x))
        x = ts._apply_gaussian_filter_complex(x.reshape(bsz, 1, n, n), kernel).reshape(bsz, -1)
        x = ts._normalize_batch_vectors(x, eps)
    energy_y = y.reshape(bsz, -1).sum(dim=1, keepdim=True)
    energy_x = operator.intensity(x).reshape(bsz, -1).sum(dim=1, keepdim=True).clamp_min(eps)
    x = x * torch.sqrt(energy_y / energy_x).to(operator.cdtype)
    if cfg.init_project:
        x = ts._project_unit_modulus(x, eps)  # patched to the passive-object projection
        x = ts._amplitude_projection_refine(x, y, operator, max(5, int(cfg.init_power_iters)), eps)
    return x


def uniform_init(setup: RealSetup, batch: int, amplitude: float, cdtype, device) -> torch.Tensor:
    """Constant object on the projection support (the default initialization of RPI)."""
    x = torch.as_tensor(setup.support_proj.reshape(1, -1), dtype=cdtype, device=device) * float(amplitude)
    return x.repeat(batch, 1)


def sharpen_policy(controller: AgentController, temperature: float) -> None:
    """Diagnostic (not the paper's protocol): sample from sharpened action distributions.

    Categorical heads: logits / T. Beta heads: both concentration parameters / T, which keeps
    each Beta's mean and shrinks its spread. T = 1 is the trained policy; T -> 0 approaches the
    deterministic policy (most likely discrete action, mean continuous controls). Only the loaded
    controller instance is changed.
    """
    import torch.nn as nn
    from torch.distributions import Beta

    if temperature == 1.0:
        return
    t = float(temperature)

    class _Sharpened(nn.Module):
        def __init__(self, policy: nn.Module):
            super().__init__()
            self.inner = policy

        def forward(self, obs):
            out = dict(self.inner(obs))
            for key in ("solver_logits", "likelihood_logits", "prior_logits"):
                out[key] = out[key] / t
            return out

    original_beta = controller._beta_dist

    def sharpened_beta(raw_params):
        dist = original_beta(raw_params)
        return Beta(dist.concentration1 / t, dist.concentration0 / t)

    controller.policy = _Sharpened(controller.policy)
    controller._beta_dist = sharpened_beta
