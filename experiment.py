from __future__ import annotations

from dataclasses import asdict

from blocks.init import truncated_spectral as _truncated_spectral  # noqa: F401
from blocks.init import null as _null  # noqa: F401
from blocks.init import orthogonality_promoting as _orthogonality_promoting  # noqa: F401
from blocks.init import bregman_spectral as _bregman_spectral  # noqa: F401
from blocks.init.base import INITIALIZER_REGISTRY
from blocks.likelihoods import amplitude_l2 as _amplitude_l2  # noqa: F401
from blocks.likelihoods import huber as _huber  # noqa: F401
from blocks.likelihoods import poisson as _poisson  # noqa: F401
from blocks.likelihoods.base import LIKELIHOOD_REGISTRY
from blocks.priors import diffusion_adapter as _diffusion  # noqa: F401
from blocks.priors import drunet_legacy as _drunet_legacy  # noqa: F401
from blocks.priors import identity as _identity_prior  # noqa: F401
from blocks.priors import latent_generator_adapter as _latent_generator  # noqa: F401
from blocks.priors import tv_legacy as _tv_legacy  # noqa: F401
from blocks.priors.base import PRIOR_REGISTRY
from blocks.solvers import admm as _admm  # noqa: F401
from blocks.solvers import amplitude_flow as _amplitude_flow  # noqa: F401
from blocks.solvers import ap as _ap  # noqa: F401
from blocks.solvers import hio as _hio  # noqa: F401
from blocks.solvers import phasemax as _phasemax  # noqa: F401
from blocks.solvers import raar as _raar  # noqa: F401
from blocks.solvers import wirtinger_flow as _wirtinger_flow  # noqa: F401
from blocks.solvers.base import SOLVER_REGISTRY
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from utils.metrics import compute_global_phase_psnr


class CDPExperiment:
    def __init__(self, cfg: CDPConfig):
        self.cfg = cfg
        self.initializer = INITIALIZER_REGISTRY.build(cfg.init)
        self.solver = SOLVER_REGISTRY.build(cfg.solver)
        self.prior = PRIOR_REGISTRY.build(cfg.prior)
        self.likelihood = LIKELIHOOD_REGISTRY.build(cfg.likelihood)

    def summary(self) -> dict[str, object]:
        return {
            "config": asdict(self.cfg),
            "initializer": self.initializer.name,
            "solver": self.solver.name,
            "prior": self.prior.name,
            "likelihood": self.likelihood.name,
        }

    def initialize(self, y, operator: CDPOperator):
        self.prior.prepare(self.cfg)
        return self.initializer.build(y, operator, self.cfg)

    def run(self, y, operator: CDPOperator, x_true=None):
        x0 = self.initialize(y, operator)
        state = self.solver.initialize(x0, y, operator, self.likelihood, self.prior, self.cfg)
        state.metadata["x_init"] = x0.detach().clone()
        self._record_state(state, operator, x_true)

        for _ in range(int(self.cfg.max_iters)):
            state = self.solver.step(state, operator, self.likelihood, self.cfg)
            if self.solver.supports_prior_hook and state.iteration % max(int(self.cfg.prior_every), 1) == 0:
                state = self.solver.apply_prior(state, self.prior, self.cfg)
            self._record_state(state, operator, x_true)

        state = self.solver.finalize(state, operator, self.likelihood, self.cfg)
        x_hat = state.x
        state.metadata["x_hat"] = x_hat.detach().clone()
        if x_true is not None:
            state.metadata["final_psnr"] = compute_global_phase_psnr(x_hat, x_true)
        return x_hat, state

    def _record_state(self, state, operator: CDPOperator, x_true=None) -> None:
        loss = float(self.likelihood.loss(state.x, state.y, operator, self.cfg).item())
        metrics = {}
        if x_true is not None:
            metrics["psnr"] = compute_global_phase_psnr(state.x, x_true)
        for key in ("field_residual", "prior_residual", "field_dual_residual", "prior_dual_residual"):
            value = state.metadata.get(key)
            if value is not None:
                metrics[key] = float(value)
        state.record(loss=loss, **metrics)
