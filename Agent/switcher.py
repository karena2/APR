from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Tuple

import torch

from Agent.controller import AgentController, AgentRLConfig, AgentRollout
from blocks.likelihoods import LIKELIHOOD_REGISTRY  # noqa: F401
from blocks.priors import PRIOR_REGISTRY  # noqa: F401
from blocks.solvers import unrolled_raf as _unrolled_raf  # noqa: F401
from blocks.solvers import SOLVER_REGISTRY  # noqa: F401
from blocks.solvers.common import project_unit_modulus
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from core.state import SolverState
from utils.metrics import compute_global_phase_psnr


class AgenticCDPSwitcher:
    DEFAULT_SOLVERS: Tuple[str, ...] = ("raar", "admm", "amplitude_flow", "unrolled_raf")
    DEFAULT_LIKELIHOODS: Tuple[str, ...] = ("robust", "amplitude")
    DEFAULT_PRIORS: Tuple[str, ...] = ("none", "drunet_legacy", "tv_legacy")

    def __init__(
        self,
        cfg: CDPConfig,
        max_iter: Optional[int] = None,
        controller: Optional[AgentController] = None,
        rl_config: Optional[AgentRLConfig] = None,
        solver_names: Optional[List[str]] = None,
        likelihood_names: Optional[List[str]] = None,
        prior_names: Optional[List[str]] = None,
        eps: float = 1e-8,
    ):
        self.cfg = cfg
        self.max_iter = int(max_iter if max_iter is not None else cfg.max_iters)
        self.controller = controller
        self.rl_config = rl_config or AgentRLConfig()
        self.solver_names = list(solver_names or self.DEFAULT_SOLVERS)
        self.likelihood_names = list(likelihood_names or self.DEFAULT_LIKELIHOODS)
        self.prior_names = list(prior_names or self.DEFAULT_PRIORS)
        self.eps = float(eps)

        self.solvers = {name: SOLVER_REGISTRY.build(name) for name in self.solver_names}
        self.likelihoods = {name: LIKELIHOOD_REGISTRY.build(name) for name in self.likelihood_names}
        self.priors = {name: PRIOR_REGISTRY.build(name) for name in self.prior_names}
        self.canonical_likelihood = LIKELIHOOD_REGISTRY.build("amplitude")
        self._prepare_priors()

    def _prepare_priors(self) -> None:
        for prior in self.priors.values():
            prior.prepare(self.cfg)

    def _log1p_scalar(self, value: torch.Tensor, device: torch.device) -> torch.Tensor:
        value = torch.nan_to_num(value.detach().reshape(()), nan=0.0, posinf=1e6, neginf=0.0).abs()
        return torch.log1p(value).to(device=device, dtype=torch.float32)

    def _measurement_residual(self, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator) -> torch.Tensor:
        pred_amp = operator.field(x).abs()
        meas_amp = torch.sqrt(y.clamp_min(0.0) + self.eps)
        num = torch.linalg.norm((pred_amp - meas_amp).reshape(y.shape[0], -1), dim=1)
        den = torch.linalg.norm(meas_amp.reshape(y.shape[0], -1), dim=1).clamp_min(self.eps)
        return (num / den).mean()

    def _safe_loss(self, likelihood, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        try:
            loss = likelihood.loss(x, y, operator, cfg).mean()
        except Exception:
            loss = torch.tensor(float("inf"), device=x.device, dtype=x.real.dtype)
        return torch.nan_to_num(loss, nan=1e6, posinf=1e6, neginf=1e6)

    def _safe_grad_norm(self, likelihood, x: torch.Tensor, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        try:
            grad = likelihood.gradient(x, y, operator, cfg)
            grad_norm = torch.linalg.norm(grad.reshape(grad.shape[0], -1), dim=1).mean()
        except Exception:
            grad_norm = torch.tensor(0.0, device=x.device, dtype=x.real.dtype)
        return torch.nan_to_num(grad_norm, nan=0.0, posinf=1e6, neginf=0.0)

    def _finite_state(self, state: SolverState) -> bool:
        tensors = [state.x]
        if state.z is not None:
            tensors.append(state.z)
        if state.dual is not None:
            tensors.append(state.dual)
        return all(torch.isfinite(tensor).all().item() for tensor in tensors)

    def _ratio(self, idx: Optional[int], count: int, device: torch.device) -> torch.Tensor:
        value = 0.0 if idx is None else idx / max(count - 1, 1)
        return torch.tensor(value, device=device, dtype=torch.float32)

    def _build_obs(
        self,
        x_k: torch.Tensor,
        x_prev: torch.Tensor,
        y: torch.Tensor,
        operator: CDPOperator,
        likelihood,
        cfg: CDPConfig,
        step: int,
        last_solver: Optional[int],
        last_likelihood: Optional[int],
        last_prior: Optional[int],
        step_prev: float,
        rho_prev: float,
        raar_prev: float,
        prior_strength_prev: float,
        x_true: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = x_k.device
        active_loss = self._safe_loss(likelihood, x_k, y, operator, cfg)
        canonical_loss = self._safe_loss(self.canonical_likelihood, x_k, y, operator, cfg)
        grad_norm = self._safe_grad_norm(likelihood, x_k, y, operator, cfg)
        update_residual = torch.linalg.norm((x_k - x_prev).reshape(x_k.shape[0], -1), dim=1).mean()
        update_residual = update_residual / torch.linalg.norm(x_prev.reshape(x_prev.shape[0], -1), dim=1).mean().clamp_min(self.eps)
        meas_residual = self._measurement_residual(x_k, y, operator)
        iter_ratio = torch.tensor(step / max(self.max_iter, 1), device=device, dtype=torch.float32)
        psnr_val = (
            torch.tensor(compute_global_phase_psnr(x_k, x_true), device=device, dtype=torch.float32)
            if x_true is not None
            else torch.tensor(0.0, device=device, dtype=torch.float32)
        )
        no_reference_quality = -self._log1p_scalar(meas_residual, device)

        obs_vec = torch.stack(
            [
                self._log1p_scalar(active_loss, device),
                self._log1p_scalar(canonical_loss, device),
                no_reference_quality,
                self._log1p_scalar(grad_norm, device),
                self._log1p_scalar(update_residual, device),
                iter_ratio,
                self._ratio(last_solver, len(self.solver_names), device),
                self._ratio(last_likelihood, len(self.likelihood_names), device),
                self._ratio(last_prior, len(self.prior_names), device),
                torch.tensor(float(step_prev), device=device, dtype=torch.float32),
                torch.tensor(float(rho_prev), device=device, dtype=torch.float32),
                torch.tensor(float(raar_prev), device=device, dtype=torch.float32),
                torch.tensor(float(prior_strength_prev), device=device, dtype=torch.float32),
                self._log1p_scalar(meas_residual, device),
            ]
        )
        obs_vec = torch.nan_to_num(obs_vec, nan=0.0, posinf=1e3, neginf=-1e3)
        return obs_vec, canonical_loss.detach(), psnr_val.detach(), update_residual.detach()

    def _action_to_cfg(
        self,
        solver_name: str,
        likelihood_name: str,
        prior_name: str,
        step_size: torch.Tensor,
        rho: torch.Tensor,
        raar_beta: torch.Tensor,
        prior_strength: torch.Tensor,
    ) -> CDPConfig:
        step_value = float(step_size.detach().item())
        return replace(
            self.cfg,
            solver=solver_name,
            likelihood=likelihood_name,
            prior=prior_name,
            step_size=step_value,
            admm_rho=float(rho.detach().item()),
            raar_beta=float(raar_beta.detach().item()),
            phasemax_step=step_value,
            prior_strength=float(prior_strength.detach().item()),
        )

    def _fixed_action(self, x: torch.Tensor, fixed_action: Optional[Dict[str, object]]) -> Dict[str, torch.Tensor | int | str]:
        fixed_action = fixed_action or {}
        return {
            "solver_name": str(fixed_action.get("solver", self.solver_names[0])),
            "likelihood_name": str(fixed_action.get("likelihood", self.likelihood_names[0])),
            "prior_name": str(fixed_action.get("prior", self.prior_names[0])),
            "step_size": torch.tensor(float(fixed_action.get("step_size", self.cfg.step_size)), device=x.device, dtype=x.real.dtype),
            "rho": torch.tensor(float(fixed_action.get("rho", self.cfg.admm_rho)), device=x.device, dtype=x.real.dtype),
            "raar_beta": torch.tensor(float(fixed_action.get("raar_beta", self.cfg.raar_beta)), device=x.device, dtype=x.real.dtype),
            "prior_strength": torch.tensor(
                float(fixed_action.get("prior_strength", self.cfg.prior_strength)),
                device=x.device,
                dtype=x.real.dtype,
            ),
        }

    def _should_reset_state(
        self,
        state: Optional[SolverState],
        solver_idx: int,
        likelihood_idx: int,
        prior_idx: int,
        last_solver_idx: Optional[int],
        last_likelihood_idx: Optional[int],
        last_prior_idx: Optional[int],
        solver_name: str,
    ) -> bool:
        if state is None:
            return True
        if solver_idx != last_solver_idx:
            return True
        if likelihood_idx != last_likelihood_idx:
            return True
        return solver_name == "on_red" and prior_idx != last_prior_idx

    def _apply_prior_if_needed(
        self,
        state: SolverState,
        solver,
        prior,
        prior_name: str,
        cfg: CDPConfig,
        total_step: int,
    ) -> SolverState:
        if prior_name == "none":
            return state
        if float(cfg.prior_strength) <= 0.0:
            return state
        if int(cfg.prior_every) > 0 and (total_step + 1) % max(int(cfg.prior_every), 1) != 0:
            return state
        if solver.name == "on_red":
            return state
        if solver.supports_prior_hook:
            return solver.apply_prior(state, prior, cfg)

        x_before = state.x
        x_after = project_unit_modulus(prior.apply(x_before, cfg), float(cfg.eps))
        residual = torch.linalg.norm((x_after - x_before).reshape(x_before.shape[0], -1), dim=1).mean()
        state.x = x_after
        state.metadata["prior_residual"] = float(residual.item())
        state.metadata["prior_applications"] = int(state.metadata.get("prior_applications", 0)) + 1
        return state

    def _compute_reward(
        self,
        psnr_curr: torch.Tensor,
        psnr_next: torch.Tensor,
        canonical_curr: torch.Tensor,
        canonical_next: torch.Tensor,
        residual: torch.Tensor,
        done: bool,
        has_ground_truth: bool,
    ) -> torch.Tensor:
        reward = torch.tensor(-self.rl_config.iter_cost, device=canonical_next.device, dtype=canonical_next.dtype)
        if self.rl_config.reward_type == "psnr" and has_ground_truth:
            reward = reward + (psnr_next - psnr_curr).to(reward.device)
            if done:
                reward = reward + self.rl_config.terminal_weight * psnr_next.to(reward.device)
        else:
            reward = reward + (canonical_curr - canonical_next)
        reward = reward - self.rl_config.convergence_weight * residual.to(reward.device)
        return reward.detach()

    def forward(
        self,
        x0: torch.Tensor,
        y: torch.Tensor,
        operator: CDPOperator,
        mode: str = "rl",
        controller: Optional[AgentController] = None,
        rollout: Optional[AgentRollout] = None,
        x_true: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        fixed_action: Optional[Dict[str, object]] = None,
        store_history: bool = True,
        history_stride: int = 1,
        store_on_cpu: bool = False,
        return_actions: bool = False,
    ):
        x_k = x0
        x_prev = x0
        hist = [] if store_history else None
        actions = [] if return_actions else None
        ctrl = controller or self.controller

        step_prev = float(self.cfg.step_size)
        rho_prev = float(self.cfg.admm_rho)
        raar_prev = float(self.cfg.raar_beta)
        prior_strength_prev = float(self.cfg.prior_strength)
        last_solver_idx: Optional[int] = None
        last_likelihood_idx: Optional[int] = None
        last_prior_idx: Optional[int] = None
        state: Optional[SolverState] = None

        for it in range(self.max_iter):
            obs_likelihood_name = self.likelihood_names[last_likelihood_idx] if last_likelihood_idx is not None else self.likelihood_names[0]
            obs_likelihood = self.likelihoods[obs_likelihood_name]
            obs_cfg = replace(self.cfg, likelihood=obs_likelihood_name)
            obs_vec, canonical_curr, psnr_curr, _ = self._build_obs(
                x_k,
                x_prev,
                y,
                operator,
                obs_likelihood,
                obs_cfg,
                it,
                last_solver_idx,
                last_likelihood_idx,
                last_prior_idx,
                step_prev,
                rho_prev,
                raar_prev,
                prior_strength_prev,
                x_true,
            )

            if mode == "rl":
                if ctrl is None:
                    raise ValueError("RL mode requested but no AgentController was provided.")
                action = ctrl.select_action(obs_vec, deterministic=deterministic)
                solver_idx = int(action["solver"].item())
                likelihood_idx = int(action["likelihood"].item())
                prior_idx = int(action["prior"].item())
                solver_name = self.solver_names[solver_idx]
                likelihood_name = self.likelihood_names[likelihood_idx]
                prior_name = self.prior_names[prior_idx]
                step_size = action["step_size"]
                rho = action["rho"]
                raar_beta = action["raar_beta"]
                prior_strength = action["prior_strength"]
            else:
                fixed = self._fixed_action(x_k, fixed_action)
                solver_name = str(fixed["solver_name"])
                likelihood_name = str(fixed["likelihood_name"])
                prior_name = str(fixed["prior_name"])
                solver_idx = self.solver_names.index(solver_name)
                likelihood_idx = self.likelihood_names.index(likelihood_name)
                prior_idx = self.prior_names.index(prior_name)
                step_size = fixed["step_size"]
                rho = fixed["rho"]
                raar_beta = fixed["raar_beta"]
                prior_strength = fixed["prior_strength"]
                action = None

            solver = self.solvers[solver_name]
            likelihood = self.likelihoods[likelihood_name]
            prior = self.priors[prior_name]
            step_cfg = self._action_to_cfg(
                solver_name,
                likelihood_name,
                prior_name,
                step_size,
                rho,
                raar_beta,
                prior_strength,
            )

            with torch.no_grad():
                rejected_nonfinite = False
                if self._should_reset_state(
                    state,
                    solver_idx,
                    likelihood_idx,
                    prior_idx,
                    last_solver_idx,
                    last_likelihood_idx,
                    last_prior_idx,
                    solver_name,
                ):
                    state = solver.initialize(x_k, y, operator, likelihood, prior, step_cfg)
                state = solver.step(state, operator, likelihood, step_cfg)
                state = self._apply_prior_if_needed(state, solver, prior, prior_name, step_cfg, it)
                if self._finite_state(state):
                    x_next = state.x
                else:
                    rejected_nonfinite = True
                    state = None
                    x_next = x_k
                canonical_next = self._safe_loss(self.canonical_likelihood, x_next, y, operator, step_cfg).detach()
                psnr_next = (
                    torch.tensor(compute_global_phase_psnr(x_next, x_true), device=x_next.device, dtype=torch.float32)
                    if x_true is not None
                    else torch.tensor(0.0, device=x_next.device, dtype=torch.float32)
                )
                res_next = torch.linalg.norm((x_next - x_k).reshape(x_k.shape[0], -1), dim=1).mean()
                res_next = res_next / torch.linalg.norm(x_k.reshape(x_k.shape[0], -1), dim=1).mean().clamp_min(self.eps)
                active_next = self._safe_loss(likelihood, x_next, y, operator, step_cfg).detach()

            done = it == self.max_iter - 1
            reward = self._compute_reward(
                psnr_curr,
                psnr_next,
                canonical_curr,
                canonical_next,
                res_next,
                done,
                x_true is not None,
            )

            if rollout is not None and mode == "rl" and action is not None:
                action_info = {
                    "solver": torch.tensor(solver_idx, device=x_k.device),
                    "likelihood": torch.tensor(likelihood_idx, device=x_k.device),
                    "prior": torch.tensor(prior_idx, device=x_k.device),
                    "step_unit": action["step_unit"].detach(),
                    "rho_unit": action["rho_unit"].detach(),
                    "raar_unit": action["raar_unit"].detach(),
                    "prior_strength_unit": action["prior_strength_unit"].detach(),
                    "logprob": action["logprob"],
                    "entropy": action["entropy"],
                    "value": action["value"],
                }
                rollout.add(obs_vec, action_info, reward, done)

            if return_actions:
                actions.append(
                    {
                        "step": it,
                        "solver_idx": solver_idx,
                        "solver": solver_name,
                        "likelihood_idx": likelihood_idx,
                        "likelihood": likelihood_name,
                        "prior_idx": prior_idx,
                        "prior": prior_name,
                        "step_size": float(step_size.detach().item()),
                        "admm_rho": float(rho.detach().item()),
                        "raar_beta": float(raar_beta.detach().item()),
                        "prior_strength": float(prior_strength.detach().item()),
                        "psnr": float(psnr_next.detach().item()),
                        "canonical_loss": float(canonical_next.detach().item()),
                        "active_loss": float(active_next.detach().item()),
                        "reward": float(reward.detach().item()),
                        "nonfinite_rejected": bool(rejected_nonfinite),
                    }
                )

            if store_history and (history_stride is None or it % max(history_stride, 1) == 0):
                x_store = x_next.detach()
                if store_on_cpu:
                    x_store = x_store.cpu()
                hist.append(x_store)

            x_prev = x_k
            x_k = x_next
            step_prev = float(step_size.detach().item())
            rho_prev = float(rho.detach().item())
            raar_prev = float(raar_beta.detach().item())
            prior_strength_prev = float(prior_strength.detach().item())
            last_solver_idx = solver_idx
            last_likelihood_idx = likelihood_idx
            last_prior_idx = prior_idx

        if return_actions:
            return x_k, (hist if store_history else []), actions
        return x_k, (hist if store_history else [])
