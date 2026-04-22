from __future__ import annotations

import math

import torch


def complex_to_prior_representation(x: torch.Tensor, domain: str) -> torch.Tensor:
    side = int(round(math.sqrt(x.shape[1])))
    x_img = x.reshape(x.shape[0], side, side)
    if domain == "phase":
        return torch.angle(x_img).unsqueeze(1).to(dtype=x.real.dtype)
    if domain == "cossin":
        phase = torch.angle(x_img)
        return torch.stack((torch.cos(phase), torch.sin(phase)), dim=1).to(dtype=x.real.dtype)
    raise ValueError(f"Unsupported prior domain: {domain}")


def prior_representation_to_complex(rep: torch.Tensor, domain: str, cdtype: torch.dtype) -> torch.Tensor:
    if domain == "phase":
        phase = ((rep[:, 0] + torch.pi) % (2.0 * torch.pi)) - torch.pi
        return torch.exp(1j * phase.to(cdtype)).reshape(rep.shape[0], -1)
    if domain == "cossin":
        norm = torch.linalg.vector_norm(rep, dim=1, keepdim=True).clamp_min(1e-8)
        rep = rep / norm
        return torch.complex(rep[:, 0], rep[:, 1]).to(cdtype).reshape(rep.shape[0], -1)
    raise ValueError(f"Unsupported prior domain: {domain}")


def scale_representation(rep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rep_min = rep.amin(dim=(-2, -1), keepdim=True)
    rep_max = rep.amax(dim=(-2, -1), keepdim=True)
    dynamic = (rep_max - rep_min).clamp_min(1e-8)
    return (rep - rep_min) / dynamic, rep_min, dynamic


def unscale_representation(rep_scaled: torch.Tensor, rep_min: torch.Tensor, dynamic: torch.Tensor) -> torch.Tensor:
    return rep_scaled * dynamic + rep_min
