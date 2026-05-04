from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.weight_norm as weight_norm
from torch.distributions import Categorical


def _conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class TFPnPBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = _conv3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = _conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class TFPnPResNetEncoder(nn.Module):
    """ResNet-18 encoder used by the original TFPnP policy networks."""

    def __init__(self, num_inputs: int):
        super().__init__()
        self.in_planes = 64
        self.conv1 = _conv3x3(num_inputs, 64, stride=2)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, stride=2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for block_stride in strides:
            layers.append(TFPnPBasicBlock(self.in_planes, planes, block_stride))
            self.in_planes = planes * TFPnPBasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(state)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class TFPnPResNetActorIADMM(nn.Module):
    """Original TFPnP-style actor for inexact ADMM: stop, sigma_d, mu, tau."""

    def __init__(
        self,
        num_inputs: int,
        action_bundle: int,
        action_range: OrderedDict[str, dict[str, float]] | None = None,
    ):
        super().__init__()
        self.in_dim = int(num_inputs)
        self.num_actions = 3
        self.action_bundle = int(action_bundle)
        self.action_range = action_range or OrderedDict(
            {
                "sigma_d": {"scale": 70.0 / 255.0, "shift": 0.0},
                "mu": {"scale": 1.0, "shift": 0.0},
                "tau": {"scale": 2.0, "shift": 0.0},
            }
        )
        self.actor_encoder = TFPnPResNetEncoder(num_inputs)
        self.fc_softmax = nn.Sequential(nn.Linear(512, 2), nn.Softmax(dim=1))
        self.fc_deterministic = nn.Sequential(
            nn.Linear(512, self.action_bundle * self.num_actions),
            nn.Sigmoid(),
        )

    def action_mapping(self, action_deterministic: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        chunk_size = int(action_deterministic.shape[1] // self.num_actions)
        action_values = torch.split(action_deterministic, chunk_size, dim=1)
        action = OrderedDict()
        for i, key in enumerate(self.action_range):
            action[key] = action_values[i] * self.action_range[key]["scale"] + self.action_range[key]["shift"]
        return action

    def forward(
        self,
        state: torch.Tensor,
        idx_stop: torch.Tensor | None = None,
        train: bool = False,
        hidden: torch.Tensor | None = None,
    ) -> tuple[OrderedDict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor | None]:
        x = self.actor_encoder(state)
        x = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)

        action_probs = self.fc_softmax(x)
        action_deterministic = self.fc_deterministic(x)
        dist = Categorical(action_probs)
        dist_entropy = dist.entropy().unsqueeze(1)

        if idx_stop is None:
            idx_stop = dist.sample() if train else torch.argmax(action_probs, dim=1)

        action_logprob = dist.log_prob(idx_stop).unsqueeze(1)
        action = self.action_mapping(action_deterministic)
        action["idx_stop"] = idx_stop
        return action, action_logprob, dist_entropy, hidden

    def init_state(self, batch_size: int) -> torch.Tensor:
        return torch.zeros(batch_size)


class TFPnPTReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x - self.alpha) + self.alpha


def _wn_conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Module:
    return weight_norm(nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=True))


class TFPnPCriticBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = _wn_conv3x3(in_planes, planes, stride)
        self.conv2 = _wn_conv3x3(planes, planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                weight_norm(nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=True))
            )
        self.relu_1 = TFPnPTReLU()
        self.relu_2 = TFPnPTReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu_1(self.conv1(x))
        out = self.conv2(out)
        out = out + self.shortcut(x)
        return self.relu_2(out)


class TFPnPResNetCritic(nn.Module):
    """Weight-normalized ResNet critic from TFPnP MDDPG."""

    def __init__(self, num_inputs: int):
        super().__init__()
        self.in_planes = 64
        self.conv1 = _wn_conv3x3(num_inputs, 64, stride=2)
        self.layer1 = self._make_layer(64, 2, stride=2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.fc = nn.Linear(512, 1)
        self.relu_1 = TFPnPTReLU()

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for block_stride in strides:
            layers.append(TFPnPCriticBlock(self.in_planes, planes, block_stride))
            self.in_planes = planes * TFPnPCriticBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu_1(self.conv1(x))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)
        return self.fc(x)


class _ConvLayer(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int | None = None,
        act: nn.Module | None = None,
    ):
        super().__init__()
        padding = padding if padding is not None else (kernel_size - 1) // 2
        self.add_module(
            "conv2d",
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=True),
        )
        if act is not None:
            self.add_module("act", act)


class _ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, channels: int, num_layers: int = 3):
        super().__init__()
        self.add_module("conv-0", _ConvLayer(in_channels, channels, 3, 1, act=nn.LeakyReLU(0.2)))
        for idx in range(1, num_layers):
            self.add_module(f"conv-{idx}", _ConvLayer(channels, channels, 3, 1, act=nn.LeakyReLU(0.2)))


class _InConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = _ConvBlock(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.mpconv = nn.Sequential(nn.MaxPool2d(2), _ConvBlock(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mpconv(x)


class _Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = _ConvBlock(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, (diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2))
        return self.conv(torch.cat([x2, x1], dim=1))


class TFPnPResidualUNet(nn.Module):
    """Residual U-Net denoiser from TFPnP, kept local to avoid external imports."""

    def __init__(self, in_channels: int = 3, out_channels: int = 2, requires_grad: bool = False):
        super().__init__()
        self.inc = _InConv(in_channels, 32)
        self.down1 = _Down(32, 64)
        self.down2 = _Down(64, 128)
        self.down3 = _Down(128, 256)
        self.down4 = _Down(256, 512)
        self.up1 = _Up(512 + 256, 256)
        self.up2 = _Up(256 + 128, 128)
        self.up3 = _Up(128 + 64, 64)
        self.up4 = _Up(64 + 32, 32)
        self.outc = nn.Conv2d(32, out_channels, 1)

        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        noisy_img = x
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        residual = self.outc(x)
        channels = residual.shape[1]
        return noisy_img[:, :channels] + residual
