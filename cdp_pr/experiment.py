from __future__ import annotations

from dataclasses import asdict

from cdp_pr.blocks.init import robust_spectral as _robust_spectral  # noqa: F401
from cdp_pr.blocks.init import spectral as _spectral  # noqa: F401
from cdp_pr.blocks.init import null as _null  # noqa: F401
from cdp_pr.blocks.init import orthogonality_promoting as _orthogonality_promoting  # noqa: F401
from cdp_pr.blocks.init.base import INITIALIZER_REGISTRY
from cdp_pr.blocks.likelihoods import amplitude_l2 as _amplitude_l2  # noqa: F401
from cdp_pr.blocks.likelihoods import huber as _huber  # noqa: F401
from cdp_pr.blocks.likelihoods import poisson as _poisson  # noqa: F401
from cdp_pr.blocks.likelihoods.base import LIKELIHOOD_REGISTRY
from cdp_pr.blocks.priors import diffusion_adapter as _diffusion  # noqa: F401
from cdp_pr.blocks.priors import drunet_legacy as _drunet_legacy  # noqa: F401
from cdp_pr.blocks.priors import identity as _identity_prior  # noqa: F401
from cdp_pr.blocks.priors import latent_generator_adapter as _latent_generator  # noqa: F401
from cdp_pr.blocks.priors import tv_legacy as _tv_legacy  # noqa: F401
from cdp_pr.blocks.priors.base import PRIOR_REGISTRY
from cdp_pr.blocks.refiners import consensus as _consensus  # noqa: F401
from cdp_pr.blocks.refiners import langevin as _langevin  # noqa: F401
from cdp_pr.blocks.refiners import none as _none_refiner  # noqa: F401
from cdp_pr.blocks.refiners.base import REFINER_REGISTRY
from cdp_pr.blocks.solvers import admm as _admm  # noqa: F401
from cdp_pr.blocks.solvers import ap as _ap  # noqa: F401
from cdp_pr.blocks.solvers import raar as _raar  # noqa: F401
from cdp_pr.blocks.solvers.base import SOLVER_REGISTRY
from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator
from cdp_pr.utils.metrics import compute_global_phase_psnr


class CDPExperiment:
    def __init__(self, cfg: CDPConfig):
        self.cfg = cfg
        self.initializer = INITIALIZER_REGISTRY.build(cfg.init)
        self.solver = SOLVER_REGISTRY.build(cfg.solver)
        self.prior = PRIOR_REGISTRY.build(cfg.prior)
        self.likelihood = LIKELIHOOD_REGISTRY.build(cfg.likelihood)
        self.refiner = REFINER_REGISTRY.build(cfg.refiner)

    def summary(self) -> dict[str, object]:
        return {
            "config": asdict(self.cfg),
            "initializer": self.initializer.name,
            "solver": self.solver.name,
            "prior": self.prior.name,
            "likelihood": self.likelihood.name,
            "refiner": self.refiner.name,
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
        x_hat = self.refiner.run(state, y, operator, self.prior, self.cfg)
        state.metadata["x_hat"] = x_hat.detach().clone()
        state.metadata["refined_loss"] = float(self.likelihood.loss(x_hat, y, operator, self.cfg).item())
        if x_true is not None:
            state.metadata["refined_psnr"] = compute_global_phase_psnr(x_hat, x_true)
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
