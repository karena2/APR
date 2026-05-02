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
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    ppo_epochs: int = 4
    ppo_minibatch_size: int = 256
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    normalize_advantages: bool = True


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
                "alpha_unit": info["alpha_unit"].detach(),
                "lambd": info["lambd"].detach(),
                "lambda_unit": info["lambda_unit"].detach(),
                "rho": info["rho"].detach(),
                "rho_unit": info["rho_unit"].detach(),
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

    def compute_gae_returns(self, discount: float, gae_lambda: float) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.rewards:
            empty = torch.tensor([], device=self.device)
            return empty, empty

        rewards = torch.stack([reward.reshape(()) for reward in self.rewards]).to(self.device)
        values = torch.stack([value.detach().reshape(()) for value in self.values]).to(self.device)
        dones = torch.tensor(self.dones, device=self.device, dtype=torch.float32)
        advantages = torch.zeros_like(rewards)
        next_value = torch.zeros((), device=self.device)
        next_advantage = torch.zeros((), device=self.device)

        for idx in reversed(range(rewards.numel())):
            nonterminal = 1.0 - dones[idx]
            delta = rewards[idx] + discount * next_value * nonterminal - values[idx]
            next_advantage = delta + discount * gae_lambda * nonterminal * next_advantage
            advantages[idx] = next_advantage
            next_value = values[idx]

        returns = advantages + values
        return advantages, returns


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
            "alpha_unit": alpha_unit,
            "lambd": lambd,
            "lambda_unit": lambda_unit,
            "rho": rho,
            "rho_unit": rho_unit,
            "logprob": logprob,
            "entropy": entropy,
            "value": out["value"].squeeze(0),
        }

    def _evaluate_actions(
        self,
        observations: torch.Tensor,
        algo_actions: torch.Tensor,
        alpha_units: torch.Tensor,
        lambda_units: torch.Tensor,
        rho_units: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        observations = torch.nan_to_num(observations, nan=0.0, posinf=1e3, neginf=-1e3)
        out = self.policy(observations)

        algo_dist = Categorical(logits=out["algo_logits"])
        alpha_raw = F.softplus(out["alpha_params"]) + self.config.beta_clip
        alpha_dist = Beta(alpha_raw[..., 0], alpha_raw[..., 1])
        lambda_raw = F.softplus(out["lambda_params"]) + self.config.beta_clip
        lambda_dist = Beta(lambda_raw[..., 0], lambda_raw[..., 1])
        rho_raw = F.softplus(out["rho_params"]) + self.config.beta_clip
        rho_dist = Beta(rho_raw[..., 0], rho_raw[..., 1])

        eps = self.config.beta_clip
        alpha_units = torch.clamp(alpha_units, eps, 1.0 - eps)
        lambda_units = torch.clamp(lambda_units, eps, 1.0 - eps)
        rho_units = torch.clamp(rho_units, eps, 1.0 - eps)

        logprob = (
            algo_dist.log_prob(algo_actions.long())
            + alpha_dist.log_prob(alpha_units)
            + lambda_dist.log_prob(lambda_units)
            + rho_dist.log_prob(rho_units)
        )
        entropy = algo_dist.entropy() + alpha_dist.entropy() + lambda_dist.entropy() + rho_dist.entropy()
        return logprob, entropy, out["value"]

    def update_policy(self, rollout: AlgorithmRLRollout, optimizer: torch.optim.Optimizer) -> Dict[str, float]:
        advantages, returns = rollout.compute_gae_returns(self.config.discount, self.config.gae_lambda)
        if returns.numel() == 0:
            return {
                "loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_fraction": 0.0,
            }

        device = next(self.parameters()).device
        observations = torch.stack([obs.to(device) for obs in rollout.observations])
        old_log_probs = torch.stack([logp.detach().reshape(()) for logp in rollout.log_probs]).to(device)
        returns = returns.detach().to(device)
        advantages = advantages.detach().to(device)

        if self.config.normalize_advantages and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        algo_actions = torch.stack([action["algo"].reshape(()) for action in rollout.actions]).to(device)
        alpha_units = torch.stack([action["alpha_unit"].reshape(()) for action in rollout.actions]).to(device)
        lambda_units = torch.stack([action["lambda_unit"].reshape(()) for action in rollout.actions]).to(device)
        rho_units = torch.stack([action["rho_unit"].reshape(()) for action in rollout.actions]).to(device)

        num_steps = returns.numel()
        minibatch_size = min(max(int(self.config.ppo_minibatch_size), 1), num_steps)
        last_loss = torch.tensor(0.0, device=device)
        last_policy_loss = torch.tensor(0.0, device=device)
        last_value_loss = torch.tensor(0.0, device=device)
        last_entropy = torch.tensor(0.0, device=device)
        last_approx_kl = torch.tensor(0.0, device=device)
        last_clip_fraction = torch.tensor(0.0, device=device)

        for _ in range(max(int(self.config.ppo_epochs), 1)):
            permutation = torch.randperm(num_steps, device=device)
            stop_early = False
            for start in range(0, num_steps, minibatch_size):
                idx = permutation[start : start + minibatch_size]
                new_log_probs, entropy, values = self._evaluate_actions(
                    observations[idx],
                    algo_actions[idx],
                    alpha_units[idx],
                    lambda_units[idx],
                    rho_units[idx],
                )
                log_ratio = new_log_probs - old_log_probs[idx]
                ratio = torch.exp(log_ratio)
                unclipped = ratio * advantages[idx]
                clipped = torch.clamp(ratio, 1.0 - self.config.ppo_clip, 1.0 + self.config.ppo_clip) * advantages[idx]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = F.mse_loss(values, returns[idx])
                entropy_loss = entropy.mean()
                loss = policy_loss + self.config.value_coef * value_loss - self.config.entropy_beta * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                if self.config.max_grad_norm is not None and self.config.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.parameters(), self.config.max_grad_norm)
                optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = ((ratio - 1.0).abs() > self.config.ppo_clip).float().mean()
                last_loss = loss.detach()
                last_policy_loss = policy_loss.detach()
                last_value_loss = value_loss.detach()
                last_entropy = entropy_loss.detach()
                last_approx_kl = approx_kl.detach()
                last_clip_fraction = clip_fraction.detach()

                if self.config.target_kl > 0 and approx_kl.item() > self.config.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        return {
            "loss": last_loss.item(),
            "policy_loss": last_policy_loss.item(),
            "value_loss": last_value_loss.item(),
            "entropy": last_entropy.item(),
            "approx_kl": last_approx_kl.item(),
            "clip_fraction": last_clip_fraction.item(),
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
                    "alpha_unit": action["alpha_unit"].detach(),
                    "lambd": lambda_act.detach(),
                    "lambda_unit": action["lambda_unit"].detach(),
                    "rho": rho_act.detach(),
                    "rho_unit": action["rho_unit"].detach(),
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
