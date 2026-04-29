from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import deepinv as dinv
import torch
import torch.nn as nn
import torch.nn.functional as F
from deepinv.optim.optim_iterators import (
    ADMMIteration,
    DRSIteration,
    FISTAIteration,
    GDIteration,
    HQSIteration,
    MDIteration,
    PGDIteration,
)
from torch.distributions import Beta, Categorical


@dataclass
class AlgoRLConfig:
    alpha_min: float = 1e-5
    alpha_max: float = 1e-1
    lambda_min: float = 1e-4
    lambda_max: float = 5e-2
    rho_min: float = 1e-4
    rho_max: float = 1.0
    iter_cost: float = 0.0
    convergence_weight: float = 0.0
    terminal_weight: float = 1.0
    reward_type: str = "psnr"  # psnr | fidelity
    discount: float = 0.99
    entropy_beta: float = 1e-3
    value_coef: float = 0.5
    beta_clip: float = 1e-4


class AlgorithmRLRollout:
    def __init__(self, device: torch.device):
        self.device = device
        self.reset()

    def reset(self):
        self.observations: List[torch.Tensor] = []
        self.log_probs: List[torch.Tensor] = []
        self.values: List[torch.Tensor] = []
        self.entropies: List[torch.Tensor] = []
        self.rewards: List[torch.Tensor] = []
        self.dones: List[bool] = []
        self.actions: List[Dict[str, torch.Tensor]] = []

    def add(self, obs: torch.Tensor, info: Dict[str, torch.Tensor], reward: torch.Tensor, done: bool):
        self.observations.append(obs.detach().cpu())
        self.log_probs.append(info["logprob"])
        self.values.append(info["value"])
        self.entropies.append(info["entropy"])
        self.rewards.append(torch.as_tensor(reward, device=self.device))
        self.dones.append(done)
        self.actions.append(
            {
                "algo": info["algo"].detach(),
                "alpha": info["alpha"].detach(),
                "lambd": info["lambd"].detach(),
                "rho": info["rho"].detach(),
            }
        )

    def compute_returns(self, discount: float) -> torch.Tensor:
        if not self.rewards:
            return torch.tensor([], device=self.device)

        running_return = torch.zeros(1, device=self.device)
        returns: List[torch.Tensor] = []
        for reward, done in reversed(list(zip(self.rewards, self.dones))):
            if done:
                running_return = torch.zeros_like(running_return)
            running_return = reward + discount * running_return
            returns.append(running_return)

        returns.reverse()
        return torch.stack([value.squeeze() for value in returns])


class AlgorithmPolicy(nn.Module):
    def __init__(self, obs_dim: int, num_algos: int, hidden_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.head_algo = nn.Linear(hidden_dim, num_algos)
        self.head_alpha = nn.Linear(hidden_dim, 2)
        self.head_lambda = nn.Linear(hidden_dim, 2)
        self.head_rho = nn.Linear(hidden_dim, 2)
        self.head_value = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor):
        feat = self.encoder(obs)
        return {
            "algo_logits": self.head_algo(feat),
            "alpha_params": self.head_alpha(feat),
            "lambda_params": self.head_lambda(feat),
            "rho_params": self.head_rho(feat),
            "value": self.head_value(feat).squeeze(-1),
        }


class AlgorithmController(nn.Module):
    OBS_DIM = 9

    def __init__(
        self,
        algo_names: List[str],
        obs_dim: Optional[int] = None,
        hidden_dim: int = 128,
        config: Optional[AlgoRLConfig] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.algo_names = algo_names
        self.obs_dim = obs_dim or self.OBS_DIM
        self.config = config or AlgoRLConfig()
        self.policy = AlgorithmPolicy(self.obs_dim, len(algo_names), hidden_dim=hidden_dim)
        if device is not None:
            self.to(device)

    def select_action(self, obs: torch.Tensor, deterministic: bool = False) -> Dict[str, torch.Tensor]:
        obs = torch.nan_to_num(obs, nan=0.0, posinf=1e3, neginf=-1e3)
        obs_in = obs.unsqueeze(0) if obs.dim() == 1 else obs
        out = self.policy(obs_in)

        algo_logits = out["algo_logits"].squeeze(0)
        algo_dist = Categorical(logits=algo_logits)
        algo_sample = algo_dist.probs.argmax(dim=-1) if deterministic else algo_dist.sample()

        alpha_raw = F.softplus(out["alpha_params"].squeeze(0)) + self.config.beta_clip
        alpha_dist = Beta(alpha_raw[..., 0], alpha_raw[..., 1])
        alpha_unit = alpha_dist.mean if deterministic else alpha_dist.rsample()
        alpha = self.config.alpha_min + (self.config.alpha_max - self.config.alpha_min) * alpha_unit

        lambda_raw = F.softplus(out["lambda_params"].squeeze(0)) + self.config.beta_clip
        lambda_dist = Beta(lambda_raw[..., 0], lambda_raw[..., 1])
        lambda_unit = lambda_dist.mean if deterministic else lambda_dist.rsample()
        lambd = self.config.lambda_min + (self.config.lambda_max - self.config.lambda_min) * lambda_unit

        rho_raw = F.softplus(out["rho_params"].squeeze(0)) + self.config.beta_clip
        rho_dist = Beta(rho_raw[..., 0], rho_raw[..., 1])
        rho_unit = rho_dist.mean if deterministic else rho_dist.rsample()
        rho = self.config.rho_min + (self.config.rho_max - self.config.rho_min) * rho_unit

        logprob = (
            algo_dist.log_prob(algo_sample)
            + alpha_dist.log_prob(alpha_unit)
            + lambda_dist.log_prob(lambda_unit)
            + rho_dist.log_prob(rho_unit)
        )
        entropy = algo_dist.entropy() + alpha_dist.entropy() + lambda_dist.entropy() + rho_dist.entropy()

        return {
            "algo": algo_sample,
            "alpha": alpha,
            "lambd": lambd,
            "rho": rho,
            "logprob": logprob,
            "entropy": entropy,
            "value": out["value"].squeeze(0),
        }

    def update_policy(self, rollout: AlgorithmRLRollout, optimizer: torch.optim.Optimizer) -> Dict[str, float]:
        returns = rollout.compute_returns(self.config.discount)
        if returns.numel() == 0:
            return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        log_probs = torch.stack(rollout.log_probs)
        values = torch.stack(rollout.values)
        advantages = returns.detach() - values.detach()
        policy_loss = -(log_probs * advantages).mean()
        value_loss = F.mse_loss(values, returns)
        entropy = torch.stack(rollout.entropies).mean()
        loss = policy_loss + self.config.value_coef * value_loss - self.config.entropy_beta * entropy

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        return {
            "loss": loss.item(),
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
        }


class AlgorithmSwitcherPnP(dinv.models.Reconstructor):
    DEFAULT_ALGOS: Tuple[str, ...] = ("gd", "pgd", "fista", "hqs", "admm", "drs", "md")
    GRAD_ALGOS = {"gd", "md"}

    def __init__(
        self,
        data_fidelity,
        prior_pnp,
        max_iter: int,
        base_stepsize: float,
        base_lambda: float,
        base_rho: float = 1.0,
        controller: Optional[AlgorithmController] = None,
        config: Optional[AlgoRLConfig] = None,
        algo_names: Optional[List[str]] = None,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.data_fidelity = data_fidelity
        self.prior_pnp = prior_pnp
        self.prior_red = dinv.optim.RED(prior_pnp.denoiser)
        self.max_iter = max_iter
        self.controller = controller
        self.config = config or AlgoRLConfig()
        self.eps = eps
        self.algo_names = algo_names or list(self.DEFAULT_ALGOS)
        self.iterators = {name: self._make_iterator(name) for name in self.algo_names}
        self.default_alpha = base_stepsize
        self.default_lambda = base_lambda
        self.default_rho = base_rho
        self.psnr_metric = dinv.metric.PSNR()

    def _make_iterator(self, name: str):
        name = name.lower()
        if name == "gd":
            return GDIteration()
        if name == "pgd":
            return PGDIteration()
        if name == "fista":
            return FISTAIteration()
        if name == "hqs":
            return HQSIteration()
        if name == "admm":
            return ADMMIteration()
        if name == "drs":
            return DRSIteration()
        if name == "md":
            return MDIteration()
        raise ValueError(f"Unknown algorithm {name}")

    def _init_state(self, algo_name: str, x0: torch.Tensor, physics):
        if algo_name == "fista":
            return {"est": (x0, x0), "it": 0}
        if algo_name in ("admm", "drs"):
            return {"est": (x0, torch.zeros_like(x0))}
        return {"est": (x0,)}

    def _build_params(self, algo_name: str, alpha: torch.Tensor, lambd: torch.Tensor, rho: torch.Tensor, physics):
        return {
            "stepsize": float(alpha.detach().item()),
            "lambda": float(lambd.detach().item()),
            "g_param": float(lambd.detach().item()),
            "beta": float(rho.detach().item()),
        }

    def _apply_iterator(self, algo_name: str, state: Dict, y: torch.Tensor, physics, params: Dict):
        iterator = self.iterators[algo_name]
        prior = self.prior_red if algo_name in self.GRAD_ALGOS else self.prior_pnp
        out = iterator(state, self.data_fidelity, prior, params, y, physics)
        x_next = out["est"][0]
        return x_next, out

    def _build_obs(
        self,
        x_k: torch.Tensor,
        x_prev: torch.Tensor,
        y: torch.Tensor,
        physics,
        step: int,
        last_algo: Optional[int],
        alpha_prev: float,
        lambda_prev: float,
        rho_prev: float,
        gt: Optional[torch.Tensor],
    ):
        f_val = self.data_fidelity(x_k, y, physics).mean()
        grad = self.data_fidelity.grad(x_k, y, physics)
        grad_norm = torch.norm(grad)
        residual = torch.norm(x_k - x_prev) / (torch.norm(x_prev) + self.eps)
        iter_ratio = torch.tensor(step / max(self.max_iter, 1), device=x_k.device, dtype=torch.float32)
        algo_ratio = torch.tensor(
            0.0 if last_algo is None else last_algo / max(len(self.algo_names) - 1, 1),
            device=x_k.device,
            dtype=torch.float32,
        )
        psnr_val = (
            self.psnr_metric(x_k, gt).mean().detach()
            if gt is not None
            else torch.tensor(0.0, device=x_k.device)
        )
        obs_vec = torch.tensor(
            [
                f_val.item(),
                psnr_val.item(),
                grad_norm.item(),
                residual.item(),
                iter_ratio.item(),
                algo_ratio.item(),
                float(alpha_prev),
                float(lambda_prev),
                float(rho_prev),
            ],
            device=x_k.device,
            dtype=torch.float32,
        )
        obs_vec = torch.nan_to_num(obs_vec, nan=0.0, posinf=1e3, neginf=-1e3)
        return obs_vec, f_val.detach(), psnr_val.detach(), residual.detach()

    def _compute_reward(
        self,
        psnr_curr: torch.Tensor,
        psnr_next: torch.Tensor,
        f_curr: torch.Tensor,
        f_next: torch.Tensor,
        residual: torch.Tensor,
        done: bool,
    ):
        reward = -self.config.iter_cost
        if self.config.reward_type == "psnr":
            reward = reward + (psnr_next - psnr_curr)
            if done:
                reward = reward + self.config.terminal_weight * psnr_next
        else:
            reward = reward + (f_curr - f_next)
        reward = reward - self.config.convergence_weight * residual
        return reward.detach()

    def forward(
        self,
        x0: torch.Tensor,
        y: torch.Tensor,
        physics,
        mode: str = "rl",
        controller: Optional[AlgorithmController] = None,
        rollout: Optional[AlgorithmRLRollout] = None,
        gt: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        fixed_algo: Optional[str] = None,
        fixed_params: Optional[Dict[str, float]] = None,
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
        alpha_prev = self.default_alpha
        lambda_prev = self.default_lambda
        rho_prev = self.default_rho
        state = None
        last_algo_idx: Optional[int] = None

        for it in range(self.max_iter):
            obs_vec, f_curr, psnr_curr, _ = self._build_obs(
                x_k,
                x_prev,
                y,
                physics,
                it,
                last_algo_idx,
                alpha_prev,
                lambda_prev,
                rho_prev,
                gt,
            )
            if mode == "rl":
                if ctrl is None:
                    raise ValueError("RL mode requested but no controller was provided.")
                action = ctrl.select_action(obs_vec, deterministic=deterministic)
                algo_idx = int(action["algo"].item())
                algo_name = self.algo_names[algo_idx]
                alpha_act = action["alpha"]
                lambda_act = action["lambd"]
                rho_act = action["rho"]
            else:
                algo_name = (fixed_algo or "pgd").lower()
                algo_idx = self.algo_names.index(algo_name) if algo_name in self.algo_names else 0
                fp = fixed_params or {}
                alpha_act = torch.tensor(fp.get("alpha", self.default_alpha), device=x_k.device, dtype=x_k.dtype)
                lambda_act = torch.tensor(fp.get("lambd", self.default_lambda), device=x_k.device, dtype=x_k.dtype)
                rho_act = torch.tensor(fp.get("rho", self.default_rho), device=x_k.device, dtype=x_k.dtype)

            with torch.no_grad():
                params = self._build_params(algo_name, alpha_act, lambda_act, rho_act, physics)
                if state is None or algo_idx != last_algo_idx:
                    state = self._init_state(algo_name, x_k, physics)
                x_next, state = self._apply_iterator(algo_name, state, y, physics, params)
                f_next = self.data_fidelity(x_next, y, physics).mean().detach()
                psnr_next = (
                    self.psnr_metric(x_next, gt).mean().detach()
                    if gt is not None
                    else torch.tensor(0.0, device=x_k.device)
                )
                res_next = torch.norm(x_next - x_k) / (torch.norm(x_k) + self.eps)

            done = it == self.max_iter - 1
            reward = self._compute_reward(psnr_curr, psnr_next, f_curr, f_next, res_next, done)
            if rollout is not None and mode == "rl":
                action_info = {
                    "algo": torch.tensor(algo_idx, device=x_k.device),
                    "alpha": alpha_act.detach(),
                    "lambd": lambda_act.detach(),
                    "rho": rho_act.detach(),
                    "logprob": action["logprob"],
                    "entropy": action["entropy"],
                    "value": action["value"],
                }
                rollout.add(obs_vec, action_info, reward, done)

            if return_actions and mode == "rl":
                actions.append(
                    {
                        "step": it,
                        "algo_idx": algo_idx,
                        "algo_name": algo_name,
                        "alpha": float(alpha_act.detach().item()),
                        "lambda": float(lambda_act.detach().item()),
                        "rho": float(rho_act.detach().item()),
                        "psnr": float(psnr_next.item()),
                        "f": float(f_next.item()),
                    }
                )

            if store_history and (history_stride is None or it % max(history_stride, 1) == 0):
                x_store = x_next.detach()
                if store_on_cpu:
                    x_store = x_store.cpu()
                hist.append(x_store)

            x_prev = x_k
            x_k = x_next
            alpha_prev = float(alpha_act.detach().item())
            lambda_prev = float(lambda_act.detach().item())
            rho_prev = float(rho_act.detach().item())
            last_algo_idx = algo_idx

        if return_actions:
            return x_k, (hist if store_history else []), actions
        return x_k, (hist if store_history else [])
