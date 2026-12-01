"""Learned TFPnP for coded-diffraction phase retrieval of phase objects.

Port of the phase-retrieval task of the official TFPnP implementation (Wei et al., "Tuning-free plug-and-play
proximal algorithm for inverse imaging problems", ICML 2020 / JMLR 2022; https://github.com/Vandermode/TFPnP,
tasks/pr) to the forward model, data, initializer and metric of this repository. The method is kept:

  * solver: inexact plug-and-play ADMM (IADMMSolver_PR),
        x = D_{sigma_d}(z - u),   z = z - tau (grad f(z) + mu (z - (x + u))),   u = u + x - z,
    with the amplitude loss f(z) = 1/2 || |A z| - b ||^2;
  * policy: a ResNet-18 actor that, from the solver variables, the measurements, the masks, the step index and
    the noise level, outputs the parameters (sigma_d, mu, tau) of the next `action_pack` iterations and the
    probability of stopping; a ResNet-18 critic (weight normalization, TReLU) estimates the state value;
  * training: the mixed model-free / model-based actor-critic of the official trainer (MDDPGTrainer). The
    stopping action follows the policy gradient with the advantage of the critic, and the continuous parameters
    follow the gradient of reward + discounted value through the differentiable solver. The reward is the PSNR
    gain of a decision minus a constant penalty.

What is adapted to this problem (the object is complex with unit modulus, x = exp(i phase)):

  * the forward model is this repository's CDP operator (unitary FFT, L masks, scale 1 / sqrt(L)) with its
    additive noise at a prescribed SNR, and the data are the amplitudes b = sqrt(max(y, 0));
  * the denoiser is the pretrained gray DRUNet that the APR library also uses. It is applied to the real and to the
    imaginary part of the complex image, and the result is projected onto unit-modulus objects (the official code
    denoises a real image and discards the imaginary part, which is the projection onto its own object set);
  * the solver starts from this repository's spectral initializer (the official code starts from an all-ones image);
  * the reward uses this repository's phase PSNR after global-phase alignment;
  * the policy sees the real and imaginary parts of the three solver variables.
"""
from __future__ import annotations

import math
import random
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.nn.utils.parametrizations import weight_norm

from utils.common import phase_psnr
from utils.prior_backbones import import_deepinv_symbol

# Ranges of the official actor for inexact ADMM (ResNetActor_IADMM): value = sigmoid * scale + shift
ACTION_RANGE = OrderedDict(
    sigma_d={"scale": 70.0 / 255.0, "shift": 0.0},
    mu={"scale": 1.0, "shift": 0.0},
    tau={"scale": 2.0, "shift": 0.0},
)


# ----------------------------------------------------------------------------------------------------------
# Networks (ResNet-18 as in tfpnp/policy/network.py and tfpnp/trainer/mddpg/critic.py)
# ----------------------------------------------------------------------------------------------------------
class _ActorBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(nn.Conv2d(in_planes, planes, 1, stride, bias=False), nn.BatchNorm2d(planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class _TReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return F.relu(x - self.alpha) + self.alpha


def _wn_conv(in_planes: int, planes: int, kernel: int, stride: int):
    return weight_norm(nn.Conv2d(in_planes, planes, kernel, stride, kernel // 2, bias=True))


class _CriticBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int):
        super().__init__()
        self.conv1 = _wn_conv(in_planes, planes, 3, stride)
        self.conv2 = _wn_conv(planes, planes, 3, 1)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(_wn_conv(in_planes, planes, 1, stride))
        self.relu_1, self.relu_2 = _TReLU(), _TReLU()

    def forward(self, x):
        out = self.relu_1(self.conv1(x))
        out = self.conv2(out)
        return self.relu_2(out + self.shortcut(x))


def _layers(block, in_planes: int = 64):
    stages = []
    for planes in (64, 128, 256, 512):  # ResNet-18: two blocks per stage, stride 2 at the first one
        stages.append(nn.Sequential(block(in_planes, planes, 2), block(planes, planes, 1)))
        in_planes = planes
    return nn.Sequential(*stages)


class TFPnPActor(nn.Module):
    """Policy network. Continuous parameters are deterministic; the stopping action is categorical."""

    def __init__(self, in_channels: int, action_pack: int, action_range: OrderedDict | None = None):
        super().__init__()
        self.in_channels, self.action_pack = int(in_channels), int(action_pack)
        self.action_range = action_range or ACTION_RANGE
        self.conv1 = nn.Conv2d(in_channels, 64, 3, 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layers = _layers(_ActorBlock)
        self.fc_stop = nn.Linear(512, 2)
        self.fc_parameters = nn.Linear(512, self.action_pack * len(self.action_range))

    def forward(self, ob: torch.Tensor, idx_stop: torch.Tensor | None = None, sample_stop: bool = True):
        h = self.layers(F.relu(self.bn1(self.conv1(ob))))
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)
        distribution = Categorical(F.softmax(self.fc_stop(h), dim=1))
        if idx_stop is None:
            idx_stop = distribution.sample() if sample_stop else distribution.probs.argmax(dim=1)
        unit = torch.sigmoid(self.fc_parameters(h)).view(ob.shape[0], len(self.action_range), self.action_pack)
        action = OrderedDict(
            (name, unit[:, i] * spec["scale"] + spec["shift"]) for i, (name, spec) in enumerate(self.action_range.items())
        )
        return action, idx_stop, distribution.log_prob(idx_stop).unsqueeze(1), distribution.entropy().unsqueeze(1)


class TFPnPCritic(nn.Module):
    """State-value network: ResNet-18 without batch normalization."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.conv1 = _wn_conv(in_channels, 64, 3, 2)
        self.relu_1 = _TReLU()
        self.layers = _layers(_CriticBlock)
        self.fc = nn.Linear(512, 1)

    def forward(self, ob: torch.Tensor) -> torch.Tensor:
        h = self.layers(self.relu_1(self.conv1(ob)))
        return self.fc(F.adaptive_avg_pool2d(h, 1).flatten(1))


# ----------------------------------------------------------------------------------------------------------
# Plug-and-play solver
# ----------------------------------------------------------------------------------------------------------
class PhaseObjectDenoiser(nn.Module):
    """Frozen gray DRUNet on the real and the imaginary part of a complex image, then unit modulus."""

    def __init__(self, device: torch.device, pretrained: str = "download", amp: bool = True, eps: float = 1e-8):
        super().__init__()
        drunet = import_deepinv_symbol("deepinv.models.drunet", "DRUNet")
        self.model = drunet(in_channels=1, out_channels=1, pretrained=pretrained, device=device).to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.amp = bool(amp) and device.type == "cuda"
        self.eps = float(eps)

    def train(self, mode: bool = True):  # the denoiser is never trained
        return super().train(False)

    def forward(self, w: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        batch, side = w.shape[0], int(round(math.sqrt(w.shape[1])))
        parts = torch.stack((w.real, w.imag), dim=1).reshape(2 * batch, 1, side, side)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            out = self.model((parts + 1.0) / 2.0, sigma.repeat_interleave(2).to(parts.dtype))
        out = (out.to(parts.dtype) * 2.0 - 1.0).reshape(batch, 2, side * side)
        modulus = torch.sqrt(out[:, 0].square() + out[:, 1].square() + self.eps**2)
        return torch.complex(out[:, 0] / modulus, out[:, 1] / modulus).to(w.dtype)


class InexactADMMSolver(nn.Module):
    """Inexact PnP-ADMM for the amplitude loss. Variables: (batch, 3, n) complex, holding x, z and u."""

    def __init__(self, operator, denoiser: PhaseObjectDenoiser, eps: float = 1e-8):
        super().__init__()
        self.operator, self.denoiser, self.eps = operator, denoiser, float(eps)

    @staticmethod
    def reset(x0: torch.Tensor) -> torch.Tensor:
        return torch.stack((x0, x0, torch.zeros_like(x0)), dim=1)

    @staticmethod
    def output(variables: torch.Tensor) -> torch.Tensor:
        return variables[:, 0]

    def data_gradient(self, z: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        field = self.operator.field(z)
        modulus = field.abs().clamp_min(self.eps)
        return self.operator.field_adjoint((modulus - b) / modulus * field)

    def forward(self, variables: torch.Tensor, b: torch.Tensor, action: dict) -> torch.Tensor:
        x, z, u = variables.unbind(dim=1)
        for i in range(action["sigma_d"].shape[1]):
            x = self.denoiser(z - u, action["sigma_d"][:, i])
            tau, mu = action["tau"][:, i, None], action["mu"][:, i, None]
            z = z - tau * (self.data_gradient(z, b) + mu * (z - (x + u)))
            u = u + x - z
        return torch.stack((x, z, u), dim=1)


def psnr_per_sample(x: torch.Tensor, x_true: torch.Tensor) -> torch.Tensor:
    """(batch, 1) phase PSNR after global-phase alignment; differentiable in x."""
    return phase_psnr(xh=x, xt=x_true, reduce="none").unsqueeze(1)


# ----------------------------------------------------------------------------------------------------------
# Environment state and observations
# ----------------------------------------------------------------------------------------------------------
@dataclass
class Observation:
    variables: torch.Tensor  # (batch, 3, n) complex
    x_true: torch.Tensor  # (batch, n) complex
    b: torch.Tensor  # (batch, L, side, side) measured amplitudes
    step: torch.Tensor  # (batch,) index of the decision divided by the maximum number of decisions
    sigma_n: torch.Tensor  # (batch,) standard deviation of the amplitude noise

    def __len__(self) -> int:
        return self.variables.shape[0]

    def select(self, index: torch.Tensor) -> "Observation":
        return Observation(*(getattr(self, name)[index] for name in self.__dataclass_fields__))

    def to(self, device) -> "Observation":
        return Observation(*(getattr(self, name).to(device) for name in self.__dataclass_fields__))


def observation_channels(num_masks: int) -> int:
    return 6 + num_masks + 2 * num_masks + 2


def policy_input(ob: Observation, mask_channels: torch.Tensor) -> torch.Tensor:
    """Real and imaginary parts of x, z, u; measured amplitudes; cosine and sine of the masks; step; noise level."""
    batch, side = len(ob), ob.b.shape[-1]
    variables = torch.view_as_real(ob.variables).permute(0, 1, 3, 2).reshape(batch, 6, side, side)
    constants = torch.stack((ob.step, ob.sigma_n), dim=1).view(batch, 2, 1, 1).expand(batch, 2, side, side)
    return torch.cat((variables, ob.b, mask_channels.expand(batch, -1, -1, -1), constants), dim=1).float()


def mask_channels_of(operator) -> torch.Tensor:
    masks = operator.masks  # (L, side, side) phases
    return torch.cat((torch.cos(masks), torch.sin(masks)), dim=0).unsqueeze(0).float()


def initial_observation(x_true, y, x0, operator, eps: float = 1e-8) -> Observation:
    """State at the start of an episode. The noise level is the standard deviation of the amplitude noise, as in
    the official phase-retrieval dataset (known from the simulation)."""
    b = torch.sqrt(y.clamp_min(0.0))
    sigma_n = (b - operator.field(x_true).abs()).flatten(1).std(dim=1)
    x0 = x0 / x0.abs().clamp_min(eps)
    return Observation(InexactADMMSolver.reset(x0), x_true, b, torch.zeros_like(sigma_n), sigma_n)


class ReplayMemory:
    """Ring buffer of observations kept on the CPU."""

    def __init__(self, capacity: int):
        self.capacity, self.size, self.index, self.storage = int(capacity), 0, 0, None

    def store(self, ob: Observation) -> None:
        ob = ob.to("cpu")
        if self.storage is None:
            self.storage = {name: torch.empty((self.capacity, *getattr(ob, name).shape[1:]), dtype=getattr(ob, name).dtype)
                            for name in ob.__dataclass_fields__}
        for i in range(len(ob)):
            for name, buffer in self.storage.items():
                buffer[self.index] = getattr(ob, name)[i]
            self.index = (self.index + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int, device) -> Observation:
        index = torch.as_tensor(random.sample(range(self.size), min(batch, self.size)))
        return Observation(*(self.storage[name][index] for name in Observation.__dataclass_fields__)).to(device)


# ----------------------------------------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------------------------------------
@torch.no_grad()
def tfpnp_reconstruct(actor: TFPnPActor, solver: InexactADMMSolver, ob: Observation, mask_channels: torch.Tensor,
                      max_episode_step: int, allow_stop: bool = True):
    """Deterministic rollout of one image (most likely stopping action), as the official evaluator. Returns the
    reconstruction, the PSNR after each decision and the selected parameters."""
    assert len(ob) == 1
    actor.eval()
    psnrs = [float(psnr_per_sample(solver.output(ob.variables), ob.x_true))]
    trace = []
    for decision in range(int(max_episode_step)):
        action, idx_stop, _, _ = actor(policy_input(ob, mask_channels), sample_stop=False)
        variables = solver(ob.variables, ob.b, action)
        ob = Observation(variables, ob.x_true, ob.b, ob.step + 1.0 / max_episode_step, ob.sigma_n)
        psnrs.append(float(psnr_per_sample(solver.output(variables), ob.x_true)))
        trace.append({"decision": decision, "stop": bool(idx_stop.item()),
                      **{name: [float(v) for v in values[0]] for name, values in action.items()}})
        if allow_stop and bool(idx_stop.item()):
            break
    return solver.output(ob.variables), psnrs, trace


# ----------------------------------------------------------------------------------------------------------
# Training (tfpnp/trainer/mddpg/trainer.py)
# ----------------------------------------------------------------------------------------------------------
@dataclass
class TrainOptions:
    max_episode_step: int = 6
    action_pack: int = 5
    env_batch: int = 6
    rmsize: int = 360  # the memory holds rmsize * max_episode_step observations
    warmup: int = 20
    discount: float = 0.99
    tau: float = 0.001  # moving average of the target critic
    loop_penalty: float = 0.05
    lambda_e: float = 0.2
    train_steps: int = 15000
    episode_train_times: int = 10
    validate_interval: int = 50  # episodes
    lr_switch_step: int = 10000  # learning rates of the official phase-retrieval task
    lr_actor: tuple = (5e-5, 1e-5)
    lr_critic: tuple = (1e-4, 5e-5)
    grad_clip: float = 50.0


class TFPnPTrainer:
    def __init__(self, options: TrainOptions, actor: TFPnPActor, solver: InexactADMMSolver, mask_channels: torch.Tensor,
                 sample_batch, validate, save_dir: Path, device: torch.device, log=print):
        """`sample_batch()` returns the initial Observation of a new batch of training images; `validate(actor)`
        returns the mean PSNR of the deterministic policy on the validation images."""
        self.opt, self.actor, self.solver, self.mask_channels = options, actor, solver, mask_channels
        self.sample_batch, self.validate, self.save_dir, self.device, self.log = sample_batch, validate, Path(save_dir), device, log
        self.critic = TFPnPCritic(actor.in_channels).to(device)
        self.critic_target = TFPnPCritic(actor.in_channels).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.optimizer_actor = torch.optim.Adam(self.actor.parameters())
        self.optimizer_critic = torch.optim.Adam(self.critic.parameters())
        self.memory = ReplayMemory(options.rmsize * options.max_episode_step)
        self.step, self.episode, self.best_psnr, self.history = 0, 0, -math.inf, []

    # ---- environment -------------------------------------------------------------------------------------
    def environment_forward(self, ob: Observation, action: dict):
        """Differentiable transition: next observation and PSNR gain of the decision."""
        variables = self.solver(ob.variables, ob.b, action)
        reward = psnr_per_sample(self.solver.output(variables), ob.x_true) - psnr_per_sample(
            self.solver.output(ob.variables), ob.x_true)
        return Observation(variables, ob.x_true, ob.b, ob.step + 1.0 / self.opt.max_episode_step, ob.sigma_n), reward

    # ---- one gradient step -------------------------------------------------------------------------------
    def update(self, ob: Observation) -> dict:
        opt = self.opt
        lr = int(self.step >= opt.lr_switch_step)
        for group in self.optimizer_actor.param_groups:
            group["lr"] = opt.lr_actor[lr]
        for group in self.optimizer_critic.param_groups:
            group["lr"] = opt.lr_critic[lr]

        self.actor.train()
        ob_in = policy_input(ob, self.mask_channels)
        action, idx_stop, log_prob, entropy = self.actor(ob_in, sample_stop=True)
        ob2, reward = self.environment_forward(ob, action)
        reward = reward - opt.loop_penalty
        ob2_in = policy_input(ob2, self.mask_channels)
        keep = (opt.discount * (1.0 - idx_stop.float())).unsqueeze(1)  # no value after stopping

        v_cur = self.critic(ob_in)
        with torch.no_grad():
            q_target = keep * self.critic_target(ob2_in) + reward
        advantage = (q_target - v_cur).detach()
        a2c = log_prob * advantage  # stopping action: policy gradient
        ddpg = keep * self.critic(ob2_in) + reward  # continuous parameters: gradient through the solver
        policy_objective = (a2c + ddpg + opt.lambda_e * entropy).mean()
        value_loss = F.mse_loss(v_cur, q_target)

        self.optimizer_actor.zero_grad(set_to_none=True)
        (-policy_objective).backward()
        actor_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), opt.grad_clip)
        self.optimizer_actor.step()

        self.optimizer_critic.zero_grad(set_to_none=True)  # discards the critic gradients of the policy objective
        value_loss.backward()
        critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), opt.grad_clip)
        self.optimizer_critic.step()

        with torch.no_grad():
            for target, source in zip(self.critic_target.parameters(), self.critic.parameters()):
                target.mul_(1.0 - opt.tau).add_(source, alpha=opt.tau)
        return {"objective": float(policy_objective), "value_loss": float(value_loss), "entropy": float(entropy.mean()),
                "reward": float(reward.mean()), "stop_rate": float(idx_stop.float().mean()),
                "actor_norm": float(actor_norm), "critic_norm": float(critic_norm),
                **{name: float(values.mean()) for name, values in action.items()}}

    # ---- training loop -----------------------------------------------------------------------------------
    def train(self) -> list[dict]:
        opt = self.opt
        ob = self.sample_batch()
        episode_step, tic, start = 0, time.perf_counter(), time.perf_counter()
        while self.step < opt.train_steps:
            self.step += 1
            self.actor.eval()
            with torch.no_grad():
                action, idx_stop, _, _ = self.actor(policy_input(ob, self.mask_channels), sample_stop=True)
                variables = self.solver(ob.variables, ob.b, action)
            self.memory.store(ob)
            episode_step += 1
            left = idx_stop == 0  # the items that stop leave the episode
            ob = Observation(variables, ob.x_true, ob.b, ob.step + 1.0 / opt.max_episode_step, ob.sigma_n).select(left)
            if len(ob) > 0 and episode_step < opt.max_episode_step:
                continue

            # end of the episode
            self.episode += 1
            stats = {}
            if self.step > opt.warmup:
                rows = [self.update(self.memory.sample(opt.env_batch, self.device)) for _ in range(opt.episode_train_times)]
                stats = {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}
            record = {"episode": self.episode, "step": self.step, "episode_steps": episode_step,
                      "seconds": time.perf_counter() - tic, "elapsed_min": (time.perf_counter() - start) / 60.0, **stats}
            if self.step > opt.warmup and self.episode % opt.validate_interval == 0:
                record["val_psnr"] = float(self.validate(self.actor))
                if record["val_psnr"] > self.best_psnr:
                    self.best_psnr = record["val_psnr"]
                    self.save("best")
                self.save("latest")
            self.history.append(record)
            if self.episode % 10 == 0 or "val_psnr" in record:
                self.log("[tfpnp] " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()))
            ob = self.sample_batch()
            episode_step, tic = 0, time.perf_counter()
        record = {"episode": self.episode, "step": self.step, "val_psnr": float(self.validate(self.actor)), "final": True}
        if record["val_psnr"] > self.best_psnr:
            self.best_psnr = record["val_psnr"]
            self.save("best")
        self.save("latest")
        self.history.append(record)
        self.log(f"[tfpnp] final validation PSNR {record['val_psnr']:.3f} dB (best {self.best_psnr:.3f} dB)")
        return self.history

    def save(self, name: str) -> None:
        self.save_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "critic_target": self.critic_target.state_dict(), "optimizer_actor": self.optimizer_actor.state_dict(),
                    "optimizer_critic": self.optimizer_critic.state_dict(), "step": self.step, "episode": self.episode,
                    "best_psnr": self.best_psnr, "history": self.history, "options": vars(self.opt)},
                   self.save_dir / f"training_{name}.pt")

    def resume(self, path: Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(payload["actor"])
        self.critic.load_state_dict(payload["critic"])
        self.critic_target.load_state_dict(payload["critic_target"])
        self.optimizer_actor.load_state_dict(payload["optimizer_actor"])
        self.optimizer_critic.load_state_dict(payload["optimizer_critic"])
        self.step, self.episode, self.best_psnr, self.history = payload["step"], payload["episode"], payload["best_psnr"], payload["history"]
