"""Background-aware data fidelities, matching the RPI/cdtools measurement model.

cdtools models a measured pattern as I = |F(P * U x)|^2 + b with a calibrated
detector background b and fits amplitudes with an unweighted amplitude MSE,
(sqrt(I_model) - sqrt(I_measured))^2 (tools.measurements.quadratic_background,
tools.losses.amplitude_mse). On CXIDB-175 the background carries about 40% of
the detected signal, so subtracting it and clipping at zero, as the simulated
CDP library does, distorts dim pixels.

This module replaces, at runtime and for real data only, the two APR fidelities
by background-aware versions with the same roles:

* "amplitude": 0.5 * mean( (sqrt(|Ax|^2 + b) - sqrt(y + b))^2 )       (cdtools amplitude MSE)
* "robust"   : mean( huber_delta( sqrt(|Ax|^2 + b) - sqrt(y + b) ) )

Here y is the background-subtracted data *without clipping*, so y + b is the raw
measurement; every other library component keeps seeing y (clamped at zero where
it takes square roots), exactly as before. The operator carries b in its own
normalized units (`operator.background`). Projection-type templates use the
proximal map of the background-free fidelity on the clamped data, as before.
"""
from __future__ import annotations

import torch

from blocks.likelihoods.amplitude import AmplitudeLikelihood
from blocks.likelihoods.robust import RobustAmplitudeLikelihood


def _background(operator, like: torch.Tensor) -> torch.Tensor:
    b = getattr(operator, "background", None)
    if b is None:
        return torch.zeros((), dtype=like.dtype, device=like.device)
    return b.to(dtype=like.dtype, device=like.device)


def _residual(x, y, operator, eps):
    field = operator.field(x)
    b = _background(operator, y)
    model_amp = torch.sqrt(field.abs().square() + b + eps)
    target_amp = torch.sqrt((y + b).clamp_min(0.0))
    return field, model_amp, model_amp - target_amp


class BackgroundAmplitudeLikelihood(AmplitudeLikelihood):
    name = "amplitude"

    def loss(self, x, y, operator, cfg):
        _, _, residual = _residual(x, y, operator, float(cfg.eps))
        return 0.5 * residual.square().mean()

    def gradient(self, x, y, operator, cfg):
        field, model_amp, residual = _residual(x, y, operator, float(cfg.eps))
        # d/d conj(f) of 0.5 * (sqrt(|f|^2 + b) - t)^2 in the library's convention: residual * f / sqrt(|f|^2 + b)
        score = residual / model_amp
        return operator.field_adjoint(score.to(operator.cdtype) * field)


class BackgroundRobustLikelihood(RobustAmplitudeLikelihood):
    name = "robust"

    def loss(self, x, y, operator, cfg):
        _, _, residual = _residual(x, y, operator, float(cfg.eps))
        abs_res = residual.abs()
        if self._mode(cfg) == "lad":
            return abs_res.mean()
        delta = self._delta(residual, cfg)
        quad = torch.minimum(abs_res, delta)
        return (0.5 * quad.square() + delta * (abs_res - quad)).mean()

    def gradient(self, x, y, operator, cfg):
        field, model_amp, residual = _residual(x, y, operator, float(cfg.eps))
        if self._mode(cfg) == "lad":
            score = torch.sign(residual)
        else:
            delta = self._delta(residual, cfg)
            score = torch.clamp(residual, min=-delta, max=delta)
        score = score / model_amp
        return operator.field_adjoint(score.to(operator.cdtype) * field)


def install(switcher) -> None:
    """Swap the switcher's fidelity instances (policy actions and the state's reference fidelity)."""
    if "amplitude" in switcher.likelihoods:
        switcher.likelihoods["amplitude"] = BackgroundAmplitudeLikelihood()
    if "robust" in switcher.likelihoods:
        switcher.likelihoods["robust"] = BackgroundRobustLikelihood()
    switcher.canonical_likelihood = BackgroundAmplitudeLikelihood()


# ------------------------------------------------------------------------------------------------
# Unrolled RAF with the background-aware data term
# ------------------------------------------------------------------------------------------------
# The learned Unrolled RAF action computes its own amplitude-flow gradient from sqrt(clip(y)) and
# ignores the fidelity it is given, i.e. it uses the subtract-and-clip background model that costs
# amplitude flow about 1.7 dB on this data. install_unrolled() replaces its data term by the
# background-aware residual sqrt(|Ax|^2 + b) - sqrt(y + b) with direction Ax / sqrt(|Ax|^2 + b),
# which equals the original step exactly when the operator has no background. The learned step
# sizes, reweighting and denoiser are unchanged.
# Measured on the baseline tuning frames (real non-negative object): 0.2 dB *worse* than the original
# step for both checkpoints (the network was trained with the clipped data term), so the scripts keep
# the original step by default (--unrolled-background ignore).
_UNROLLED: dict = {"original_step": None}


def _background_aware_unrolled_step(self, state, operator, likelihood, cfg):
    b = getattr(operator, "background", None)
    if b is None:
        return _UNROLLED["original_step"](self, state, operator, likelihood, cfg)
    import torch.nn.functional as F

    import blocks.solvers.unrolled_raf as ur  # projections resolved at call time (object model patches)

    del likelihood
    model = self._ensure_model(cfg, state.x.device)
    with torch.no_grad():
        layer = int(state.iteration) % int(model.num_layers)
        eps = float(cfg.eps)
        x = ur.stable_unit_projection(state.x, eps, detach_magnitude=model.detach_projection_grad)
        b = b.to(dtype=state.y.dtype, device=state.y.device)
        target = torch.sqrt((state.y + b).clamp_min(0.0))
        y_mean = state.y.reshape(state.y.shape[0], -1).mean(dim=1, keepdim=True)
        y_mean = y_mean.reshape(state.y.shape[0], 1, 1, 1).clamp_min(eps)
        field = operator.field(x)
        model_amp = torch.sqrt(field.abs().square() + b + eps)
        tau = F.softplus(model.raw_taus[layer]).to(state.y.dtype)
        weight = (state.y / (state.y + tau * y_mean + eps)).clamp(0.05, 1.0)
        grad = operator.field_adjoint((weight * (model_amp - target) / model_amp).to(operator.cdtype) * field)
        grad_norm = torch.linalg.norm(grad, dim=1, keepdim=True).clamp_min(eps)
        step = F.softplus(model.raw_steps[layer]).to(grad.real.dtype)
        x = ur.stable_unit_projection(x - step * grad / grad_norm, eps, detach_magnitude=model.detach_projection_grad)
        if model.denoiser is not None:
            lam = 0.25 * torch.sigmoid(model.raw_prior[layer]).to(grad.real.dtype)
            x_prior = model.denoiser(x, eps)
            x = ur.stable_unit_projection((1.0 - lam) * x + lam * x_prior, eps,
                                          detach_magnitude=model.detach_projection_grad)
        state.x = ur.project_unit_modulus(x, eps)
    state.iteration += 1
    state.metadata["unrolled_raf_layer"] = int(layer)
    state.metadata["unrolled_raf_checkpoint"] = str(cfg.learned_action_checkpoint)
    state.metadata["unrolled_raf_background"] = "aware"
    return state


def install_unrolled(aware: bool = True) -> None:
    """Make the Unrolled RAF action background-aware (aware=True) or restore the original step."""
    from blocks.solvers.unrolled_raf import UnrolledRAFSolver

    if _UNROLLED["original_step"] is None:
        _UNROLLED["original_step"] = UnrolledRAFSolver.step
    UnrolledRAFSolver.step = _background_aware_unrolled_step if aware else _UNROLLED["original_step"]
