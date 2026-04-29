from __future__ import annotations

import torch

from blocks.priors.base import PRIOR_REGISTRY, Prior
from config.schema import CDPConfig
from utils.prior_backbones import import_deepinv_symbol, normalize_optional_path, resolve_model_device
from utils.prior_repr import complex_to_prior_representation, prior_representation_to_complex

@PRIOR_REGISTRY.register("latent_generator")
class LatentGeneratorPriorAdapter(Prior):
    name = "latent_generator"

    def __init__(self):
        self.model = None
        self.domain = "phase"
        self.device = torch.device("cpu")
        self.enabled = False

    def prepare(self, cfg: CDPConfig) -> None:
        self.domain = str(cfg.prior_domain)
        model_path = normalize_optional_path(cfg.latent_model_path)
        self.enabled = model_path is not None
        if not self.enabled:
            self.model = None
            return

        channels = 1 if self.domain == "phase" else 2
        dim_input = int(cfg.image_size) * int(cfg.image_size) * channels

        if str(cfg.latent_backbone) != "autoencoder":
            raise ValueError(f"Unsupported latent backbone: {cfg.latent_backbone}")

        AutoEncoder = import_deepinv_symbol("deepinv.models.ae", "AutoEncoder")
        self.device = resolve_model_device(cfg.device)
        self.model = AutoEncoder(
            dim_input=dim_input,
            dim_mid=int(cfg.latent_mid_dim),
            dim_hid=int(cfg.latent_dim),
            residual=False,
        ).to(self.device)

        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()

    def apply(self, x, cfg: CDPConfig):
        if not self.enabled:
            return x
        if self.model is None:
            raise RuntimeError("LatentGeneratorPriorAdapter.prepare() must be called before apply().")

        strength = float(cfg.prior_strength)
        if strength <= 0.0:
            return x

        rep = complex_to_prior_representation(x, self.domain)
        batch = rep.shape[0]
        rep_flat = rep.reshape(batch, -1).to(self.device)

        with torch.no_grad():
            z0 = self.model.encoder(rep_flat)

        z = z0.detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([z], lr=float(cfg.latent_lr))

        for _ in range(max(1, int(cfg.latent_steps))):
            optimizer.zero_grad()
            decoded = self.model.decoder(z)
            loss = torch.mean((decoded - rep_flat) ** 2)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            decoded = self.model.decoder(z).reshape_as(rep).to(rep.device, dtype=rep.dtype)

        alpha = max(0.0, min(1.0, strength))
        rep_out = (1.0 - alpha) * rep + alpha * decoded
        return prior_representation_to_complex(rep_out, self.domain, x.dtype)
