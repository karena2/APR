from __future__ import annotations

import torch

from cdp_pr.blocks.priors.base import PRIOR_REGISTRY, Prior
from cdp_pr.config.schema import CDPConfig
from cdp_pr.utils.prior_backbones import import_deepinv_symbol, normalize_optional_path, resolve_model_device
from cdp_pr.utils.prior_repr import (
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

    def prepare(self, cfg: CDPConfig) -> None:
        self.domain = str(cfg.prior_domain)
        channels = 1 if self.domain == "phase" else 2
        pretrained = normalize_optional_path(cfg.deep_prior_pretrained)

        if pretrained == "download":
            raise ValueError(
                "diffusion adapter does not support `deep_prior_pretrained=download` for this framework setup yet. "
                "Use `none` or provide a compatible checkpoint path."
            )

        if str(cfg.diffusion_backbone) != "adm":
            raise ValueError(f"Unsupported diffusion backbone: {cfg.diffusion_backbone}")

        ADMUNet = import_deepinv_symbol("deepinv.models.guided_diffusion", "ADMUNet")
        device = resolve_model_device(cfg.device)
        self.model = ADMUNet(
            img_resolution=int(cfg.image_size),
            in_channels=channels,
            out_channels=channels,
            pretrained=pretrained,
            label_dim=0,
            device=device,
        ).to(device)
        self.model.eval()

    def apply(self, x, cfg: CDPConfig):
        if self.model is None:
            raise RuntimeError("DiffusionPriorAdapter.prepare() must be called before apply().")

        strength = float(cfg.prior_strength)
        if strength <= 0.0:
            return x

        rep = complex_to_prior_representation(x, self.domain)
        rep_scaled, rep_min, dynamic = scale_representation(rep)
        sigma = torch.full((rep.shape[0],), strength, dtype=rep.dtype, device=next(self.model.parameters()).device)
        with torch.no_grad():
            rep_out_scaled = self.model(rep_scaled.to(sigma.device), sigma=sigma)
        rep_out = unscale_representation(rep_out_scaled.to(rep.device, dtype=rep.dtype), rep_min, dynamic)
        return prior_representation_to_complex(rep_out, self.domain, x.dtype)
