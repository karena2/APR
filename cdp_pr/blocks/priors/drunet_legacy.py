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

@PRIOR_REGISTRY.register("drunet_legacy")
class DRUNetLegacyPrior(Prior):
    name = "drunet_legacy"

    def __init__(self):
        self.model = None
        self.domain = "phase"

    def prepare(self, cfg: CDPConfig) -> None:
        self.domain = str(cfg.prior_domain)
        channels = 1 if self.domain == "phase" else 2
        pretrained = normalize_optional_path(cfg.deep_prior_pretrained)

        if pretrained == "download" and channels not in {1, 3}:
            raise ValueError(
                f"deep_prior_pretrained='download' is only valid for 1 or 3 channels in DRUNet, "
                f"but prior_domain='{self.domain}' produces {channels} channels."
            )

        DRUNet = import_deepinv_symbol("deepinv.models.drunet", "DRUNet")
        device = resolve_model_device(cfg.device)
        self.model = DRUNet(
            in_channels=channels,
            out_channels=channels,
            pretrained=pretrained,
            device=device,
        ).to(device)
        self.model.eval()

    def apply(self, x, cfg: CDPConfig):
        if self.model is None:
            raise RuntimeError("DRUNetLegacyPrior.prepare() must be called before apply().")

        strength = float(cfg.prior_strength)
        if strength <= 0.0:
            return x

        rep = complex_to_prior_representation(x, self.domain)
        rep_scaled, rep_min, dynamic = scale_representation(rep)
        with torch.no_grad():
            rep_out_scaled = self.model(rep_scaled.to(next(self.model.parameters()).device), sigma=strength)
        rep_out = unscale_representation(rep_out_scaled.to(rep.device, dtype=rep.dtype), rep_min, dynamic)
        return prior_representation_to_complex(rep_out, self.domain, x.dtype)
