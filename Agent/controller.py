from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, Categorical


@dataclass
class AgentRLConfig:
    step_size_min: float = 1e-4
    step_size_max: float = 1.0
    rho_min: float = 1e-3
    rho_max: float = 2.0
    raar_beta_min: float = 0.05
    raar_beta_max: float = 0.95
    prior_strength_min: float = 0.0
    prior_strength_max: float = 0.25
    log_step_size: bool = True
    log_rho: bool = True
    iter_cost: float = 0.0
    convergence_weight: float = 0.0
    terminal_weight: float = 1.0
    reward_type: str = "psnr"  # psnr | amplitude
    discount: float = 0.95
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
    fixed_continuous_actions: bool = False
    fixed_step_size: float = 0.01
    fixed_rho: float = 3.5
    fixed_raar_beta: float = 0.55
    fixed_prior_strength: float = 0.0
    random_library_actions: bool = False
    # Evaluation-time intervention: the named component replaces the one chosen by the policy at every iteration.
    forced_solver: str = ""
    forced_likelihood: str = ""
    forced_prior: str = ""


class AgentRollout:
    def __init__(self, device: torch.device):
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.observations: List[torch.Tensor] = []
        self.log_probs: List[torch.Tensor] = []
        self.values: List[torch.Tensor] = []
        self.entropies: List[torch.Tensor] = []
        self.rewards: List[torch.Tensor] = []
        self.dones: List[bool] = []
        self.actions: List[Dict[str, torch.Tensor]] = []

    def add(self, obs: torch.Tensor, info: Dict[str, torch.Tensor], reward: torch.Tensor, done: bool) -> None:
        self.observations.append(obs.detach().cpu())
        self.log_probs.append(info["logprob"])
        self.values.append(info["value"])
        self.entropies.append(info["entropy"])
        self.rewards.append(torch.as_tensor(reward, device=self.device))
        self.dones.append(done)
        self.actions.append(
            {
                "solver": info["solver"].detach(),
                "likelihood": info["likelihood"].detach(),
                "prior": info["prior"].detach(),
                "step_unit": info["step_unit"].detach(),
                "rho_unit": info["rho_unit"].detach(),
                "raar_unit": info["raar_unit"].detach(),
                "prior_strength_unit": info["prior_strength_unit"].detach(),
            }
        )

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


class AgentPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        num_solvers: int,
        num_likelihoods: int,
        num_priors: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.head_solver = nn.Linear(hidden_dim, num_solvers)
        self.head_likelihood = nn.Linear(hidden_dim, num_likelihoods)
        self.head_prior = nn.Linear(hidden_dim, num_priors)
        self.head_step = nn.Linear(hidden_dim, 2)
        self.head_rho = nn.Linear(hidden_dim, 2)
        self.head_raar = nn.Linear(hidden_dim, 2)
        self.head_prior_strength = nn.Linear(hidden_dim, 2)
        self.head_value = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.encoder(obs)
        return {
            "solver_logits": self.head_solver(feat),
            "likelihood_logits": self.head_likelihood(feat),
            "prior_logits": self.head_prior(feat),
            "step_params": self.head_step(feat),
            "rho_params": self.head_rho(feat),
            "raar_params": self.head_raar(feat),
            "prior_strength_params": self.head_prior_strength(feat),
            "value": self.head_value(feat).squeeze(-1),
        }


class AgentController(nn.Module):
    OBS_DIM = 14

    def __init__(
        self,
        solver_names: List[str],
        likelihood_names: List[str],
        prior_names: List[str],
        obs_dim: Optional[int] = None,
        hidden_dim: int = 128,
        config: Optional[AgentRLConfig] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.solver_names = list(solver_names)
        self.likelihood_names = list(likelihood_names)
        self.prior_names = list(prior_names)
        self.obs_dim = obs_dim or self.OBS_DIM
        self.config = config or AgentRLConfig()
        self.policy = AgentPolicy(
            self.obs_dim,
            len(self.solver_names),
            len(self.likelihood_names),
            len(self.prior_names),
            hidden_dim=hidden_dim,
        )
        if device is not None:
            self.to(device)

    def _beta_dist(self, raw_params: torch.Tensor) -> Beta:
        params = F.softplus(raw_params) + self.config.beta_clip
        return Beta(params[..., 0], params[..., 1])

    def _scale_unit(self, unit: torch.Tensor, low: float, high: float, log_scale: bool = False) -> torch.Tensor:
        if log_scale:
            low_value = max(float(low), 1e-12)
            high_value = max(float(high), low_value + 1e-12)
            low_t = torch.as_tensor(low_value, device=unit.device, dtype=unit.dtype)
            high_t = torch.as_tensor(high_value, device=unit.device, dtype=unit.dtype)
            return torch.exp(torch.log(low_t) + (torch.log(high_t) - torch.log(low_t)) * unit)
        return low + (high - low) * unit

    def select_action(self, obs: torch.Tensor, deterministic: bool = False) -> Dict[str, torch.Tensor]:
        obs = torch.nan_to_num(obs, nan=0.0, posinf=1e3, neginf=-1e3)
        obs_in = obs.unsqueeze(0) if obs.dim() == 1 else obs
        out = self.policy(obs_in)

        solver_dist = Categorical(logits=out["solver_logits"].squeeze(0))
        likelihood_dist = Categorical(logits=out["likelihood_logits"].squeeze(0))
        prior_dist = Categorical(logits=out["prior_logits"].squeeze(0))

        if self.config.random_library_actions:
            solver_sample = torch.randint(len(self.solver_names), (), device=obs_in.device)
            likelihood_sample = torch.randint(len(self.likelihood_names), (), device=obs_in.device)
            prior_sample = torch.randint(len(self.prior_names), (), device=obs_in.device)
        else:
            solver_sample = solver_dist.probs.argmax(dim=-1) if deterministic else solver_dist.sample()
            likelihood_sample = likelihood_dist.probs.argmax(dim=-1) if deterministic else likelihood_dist.sample()
            prior_sample = prior_dist.probs.argmax(dim=-1) if deterministic else prior_dist.sample()

        # A forced component replaces the choice of the policy after it has been drawn, so the random stream of
        # the remaining decisions is the one of the unforced policy.
        if self.config.forced_solver:
            solver_sample = torch.full_like(solver_sample, self.solver_names.index(self.config.forced_solver))
        if self.config.forced_likelihood:
            likelihood_sample = torch.full_like(
                likelihood_sample, self.likelihood_names.index(self.config.forced_likelihood)
            )
        if self.config.forced_prior:
            prior_sample = torch.full_like(prior_sample, self.prior_names.index(self.config.forced_prior))

        step_dist = self._beta_dist(out["step_params"].squeeze(0))
        rho_dist = self._beta_dist(out["rho_params"].squeeze(0))
        raar_dist = self._beta_dist(out["raar_params"].squeeze(0))
        prior_strength_dist = self._beta_dist(out["prior_strength_params"].squeeze(0))

        step_unit = step_dist.mean if deterministic else step_dist.rsample()
        rho_unit = rho_dist.mean if deterministic else rho_dist.rsample()
        raar_unit = raar_dist.mean if deterministic else raar_dist.rsample()
        prior_strength_unit = prior_strength_dist.mean if deterministic else prior_strength_dist.rsample()

        step_size = self._scale_unit(
            step_unit,
            self.config.step_size_min,
            self.config.step_size_max,
            self.config.log_step_size,
        )
        rho = self._scale_unit(rho_unit, self.config.rho_min, self.config.rho_max, self.config.log_rho)
        raar_beta = self._scale_unit(raar_unit, self.config.raar_beta_min, self.config.raar_beta_max)
        prior_strength = self._scale_unit(
            prior_strength_unit,
            self.config.prior_strength_min,
            self.config.prior_strength_max,
        )
        if self.config.fixed_continuous_actions:
            step_size = torch.as_tensor(self.config.fixed_step_size, device=obs_in.device, dtype=obs_in.dtype)
            rho = torch.as_tensor(self.config.fixed_rho, device=obs_in.device, dtype=obs_in.dtype)
            raar_beta = torch.as_tensor(self.config.fixed_raar_beta, device=obs_in.device, dtype=obs_in.dtype)
            prior_strength = torch.as_tensor(
                self.config.fixed_prior_strength, device=obs_in.device, dtype=obs_in.dtype
            )

        logprob = (
            solver_dist.log_prob(solver_sample)
            + likelihood_dist.log_prob(likelihood_sample)
            + prior_dist.log_prob(prior_sample)
        )
        entropy = solver_dist.entropy() + likelihood_dist.entropy() + prior_dist.entropy()
        if self.config.random_library_actions:
            logprob = torch.zeros_like(logprob)
            entropy = torch.zeros_like(entropy)
        if not self.config.fixed_continuous_actions:
            logprob = (
                logprob
                + step_dist.log_prob(step_unit)
                + rho_dist.log_prob(rho_unit)
                + raar_dist.log_prob(raar_unit)
                + prior_strength_dist.log_prob(prior_strength_unit)
            )
            entropy = (
                entropy
                + step_dist.entropy()
                + rho_dist.entropy()
                + raar_dist.entropy()
                + prior_strength_dist.entropy()
            )

        return {
            "solver": solver_sample,
            "likelihood": likelihood_sample,
            "prior": prior_sample,
            "step_size": step_size,
            "step_unit": step_unit,
            "rho": rho,
            "rho_unit": rho_unit,
            "raar_beta": raar_beta,
            "raar_unit": raar_unit,
            "prior_strength": prior_strength,
            "prior_strength_unit": prior_strength_unit,
            "logprob": logprob,
            "entropy": entropy,
            "value": out["value"].squeeze(0),
        }

    def _evaluate_actions(
        self,
        observations: torch.Tensor,
        solver_actions: torch.Tensor,
        likelihood_actions: torch.Tensor,
        prior_actions: torch.Tensor,
        step_units: torch.Tensor,
        rho_units: torch.Tensor,
        raar_units: torch.Tensor,
        prior_strength_units: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        observations = torch.nan_to_num(observations, nan=0.0, posinf=1e3, neginf=-1e3)
        out = self.policy(observations)

        solver_dist = Categorical(logits=out["solver_logits"])
        likelihood_dist = Categorical(logits=out["likelihood_logits"])
        prior_dist = Categorical(logits=out["prior_logits"])
        step_dist = self._beta_dist(out["step_params"])
        rho_dist = self._beta_dist(out["rho_params"])
        raar_dist = self._beta_dist(out["raar_params"])
        prior_strength_dist = self._beta_dist(out["prior_strength_params"])

        eps = self.config.beta_clip
        step_units = torch.clamp(step_units, eps, 1.0 - eps)
        rho_units = torch.clamp(rho_units, eps, 1.0 - eps)
        raar_units = torch.clamp(raar_units, eps, 1.0 - eps)
        prior_strength_units = torch.clamp(prior_strength_units, eps, 1.0 - eps)

        logprob = (
            solver_dist.log_prob(solver_actions.long())
            + likelihood_dist.log_prob(likelihood_actions.long())
            + prior_dist.log_prob(prior_actions.long())
        )
        entropy = solver_dist.entropy() + likelihood_dist.entropy() + prior_dist.entropy()
        if not self.config.fixed_continuous_actions:
            logprob = (
                logprob
                + step_dist.log_prob(step_units)
                + rho_dist.log_prob(rho_units)
                + raar_dist.log_prob(raar_units)
                + prior_strength_dist.log_prob(prior_strength_units)
            )
            entropy = (
                entropy
                + step_dist.entropy()
                + rho_dist.entropy()
                + raar_dist.entropy()
                + prior_strength_dist.entropy()
            )
        return logprob, entropy, out["value"]

    def update_policy(self, rollout: AgentRollout, optimizer: torch.optim.Optimizer) -> Dict[str, float]:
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

        solver_actions = torch.stack([action["solver"].reshape(()) for action in rollout.actions]).to(device)
        likelihood_actions = torch.stack([action["likelihood"].reshape(()) for action in rollout.actions]).to(device)
        prior_actions = torch.stack([action["prior"].reshape(()) for action in rollout.actions]).to(device)
        step_units = torch.stack([action["step_unit"].reshape(()) for action in rollout.actions]).to(device)
        rho_units = torch.stack([action["rho_unit"].reshape(()) for action in rollout.actions]).to(device)
        raar_units = torch.stack([action["raar_unit"].reshape(()) for action in rollout.actions]).to(device)
        prior_strength_units = torch.stack(
            [action["prior_strength_unit"].reshape(()) for action in rollout.actions]
        ).to(device)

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
                    solver_actions[idx],
                    likelihood_actions[idx],
                    prior_actions[idx],
                    step_units[idx],
                    rho_units[idx],
                    raar_units[idx],
                    prior_strength_units[idx],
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
