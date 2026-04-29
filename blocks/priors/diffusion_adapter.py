from __future__ import annotations

import torch
import torch.nn.functional as F

from blocks.priors.base import PRIOR_REGISTRY, Prior
from config.schema import CDPConfig
from utils.prior_backbones import import_deepinv_symbol, normalize_optional_path, resolve_model_device
from utils.prior_repr import (
    complex_to_prior_representation,
    prior_representation_to_complex,
    scale_representation,
    unscale_representation,
)

@PRIOR_REGISTRY.register("diffusion")
class DiffusionPriorAdapter(Prior):
    name = "diffusion"

    def __init__(self):
        self.model = None
        self.domain = "phase"
        self.enabled = False
        self.model_channels = 1
        self.model_resolution: int | None = None

    def prepare(self, cfg: CDPConfig) -> None:
        self.domain = str(cfg.prior_domain)
        pretrained = normalize_optional_path(cfg.deep_prior_pretrained)
        self.enabled = pretrained is not None
        if not self.enabled:
            self.model = None
            return

        if str(cfg.diffusion_backbone) != "adm":
            raise ValueError(f"Unsupported diffusion backbone: {cfg.diffusion_backbone}")

        pretrained_key = str(pretrained).lower()
        uses_imagenet_download = pretrained_key in {"download", "edm-imagenet64-cond"}
        channels = 3 if uses_imagenet_download else (1 if self.domain == "phase" else 2)
        self.model_channels = channels
        self.model_resolution = 64 if uses_imagenet_download else int(cfg.image_size)

        ADMUNet = import_deepinv_symbol("deepinv.models.guided_diffusion", "ADMUNet")
        device = resolve_model_device(cfg.device)
        self.model = ADMUNet(
            img_resolution=int(self.model_resolution),
            in_channels=channels,
            out_channels=channels,
            pretrained=pretrained,
            label_dim=0,
            device=device,
        ).to(device)
        self.model.eval()

    def _to_model_channels(self, rep: torch.Tensor) -> torch.Tensor:
        if rep.shape[1] == self.model_channels:
            return rep
        if self.model_channels == 3 and rep.shape[1] == 1:
            return rep.repeat(1, 3, 1, 1)
        if self.model_channels == 3 and rep.shape[1] == 2:
            pad = torch.zeros_like(rep[:, :1])
            return torch.cat((rep, pad), dim=1)
        return rep[:, : self.model_channels]

    def _from_model_channels(self, rep: torch.Tensor, target_channels: int) -> torch.Tensor:
        if rep.shape[1] == target_channels:
            return rep
        if target_channels == 1:
            return rep.mean(dim=1, keepdim=True)
        if rep.shape[1] > target_channels:
            return rep[:, :target_channels]
        pad = torch.zeros(
            rep.shape[0],
            target_channels - rep.shape[1],
            *rep.shape[2:],
            dtype=rep.dtype,
            device=rep.device,
        )
        return torch.cat((rep, pad), dim=1)

    def apply(self, x, cfg: CDPConfig):
        if not self.enabled:
            return x
        if self.model is None:
            raise RuntimeError("DiffusionPriorAdapter.prepare() must be called before apply().")

        strength = float(cfg.prior_strength)
        if strength <= 0.0:
            return x

        rep = complex_to_prior_representation(x, self.domain)
        rep_scaled, rep_min, dynamic = scale_representation(rep)
        original_shape = rep_scaled.shape[-2:]
        model_input = self._to_model_channels(rep_scaled)
        if self.model_resolution is not None and original_shape != (self.model_resolution, self.model_resolution):
            model_input = F.interpolate(
                model_input,
                size=(self.model_resolution, self.model_resolution),
                mode="bilinear",
                align_corners=False,
            )

        model_device = next(self.model.parameters()).device
        sigma = torch.full((rep.shape[0],), strength, dtype=rep.dtype, device=model_device)
        class_labels = None
        if getattr(self.model, "map_label", None) is not None:
            label_dim = int(self.model.map_label.in_features)
            class_labels = torch.zeros((rep.shape[0], label_dim), dtype=rep.dtype, device=model_device)
            class_labels[:, 0] = 1.0
        with torch.no_grad():
            rep_out_scaled = self.model(model_input.to(model_device), sigma=sigma, class_labels=class_labels)
        rep_out_scaled = rep_out_scaled.to(rep.device, dtype=rep.dtype).clamp(0.0, 1.0)
        if rep_out_scaled.shape[-2:] != original_shape:
            rep_out_scaled = F.interpolate(rep_out_scaled, size=original_shape, mode="bilinear", align_corners=False)
        rep_out_scaled = self._from_model_channels(rep_out_scaled, rep.shape[1])
        rep_out = unscale_representation(rep_out_scaled, rep_min, dynamic)
        alpha = min(max(strength, 0.0), 0.25)
        rep_out = (1.0 - alpha) * rep + alpha * rep_out
        return prior_representation_to_complex(rep_out, self.domain, x.dtype)
