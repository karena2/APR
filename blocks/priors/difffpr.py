from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from blocks.priors.base import PRIOR_REGISTRY, Prior
from config.schema import CDPConfig
from utils.prior_backbones import normalize_optional_path, resolve_model_device
from utils.prior_repr import (
    complex_to_prior_representation,
    prior_representation_to_complex,
    scale_representation,
    unscale_representation,
)

from blocks.difffpr_guided_diffusion.script_util import (  # type: ignore  # noqa: E402
    args_to_dict,
    create_model_and_diffusion,
    model_and_diffusion_defaults,
)


@PRIOR_REGISTRY.register("difffpr")
class DiffFPRPrior(Prior):
    name = "difffpr"

    def __init__(self):
        self.model = None
        self.diffusion = None
        self.enabled = False
        self.domain = "phase"
        self.model_channels = 3

    def prepare(self, cfg: CDPConfig) -> None:
        self.domain = str(cfg.prior_domain)
        pretrained = normalize_optional_path(cfg.deep_prior_pretrained)
        self.enabled = pretrained is not None
        if not self.enabled:
            self.model = None
            self.diffusion = None
            return

        pretrained = Path(str(pretrained)).expanduser()
        if not pretrained.exists():
            raise FileNotFoundError(f"DiffFPR checkpoint not found: {pretrained}")

        model_config = dict(
            model_path=str(pretrained),
            image_size=int(cfg.image_size),
            num_channels=128,
            num_res_blocks=1,
            attention_resolutions="16",
            learn_sigma=True,
            class_cond=False,
            use_checkpoint=False,
            use_scale_shift_norm=True,
            resblock_updown=True,
            use_fp16=False,
        )
        args = type("Args", (), {**model_and_diffusion_defaults(), **model_config})
        model, diffusion = create_model_and_diffusion(
            **args_to_dict(args, model_and_diffusion_defaults().keys())
        )
        ckpt = torch.load(pretrained, map_location="cpu")
        model.load_state_dict(ckpt, strict=True)
        model.eval()
        device = resolve_model_device(cfg.device)
        self.model = model.to(device)
        self.diffusion = diffusion

    def _to_model_channels(self, rep: torch.Tensor) -> torch.Tensor:
        if rep.shape[1] == 3:
            return rep
        if rep.shape[1] == 1:
            return rep.repeat(1, 3, 1, 1)
        if rep.shape[1] == 2:
            pad = torch.zeros_like(rep[:, :1])
            return torch.cat((rep, pad), dim=1)
        return rep[:, :3]

    def _from_model_channels(self, rep: torch.Tensor, target_channels: int) -> torch.Tensor:
        if target_channels == 3:
            return rep[:, :3]
        if target_channels == 1:
            return rep.mean(dim=1, keepdim=True)
        return rep[:, :target_channels]

    def apply(self, x, cfg: CDPConfig):
        if not self.enabled:
            return x
        if self.model is None or self.diffusion is None:
            raise RuntimeError("DiffFPRPrior.prepare() must be called before apply().")

        strength = float(cfg.prior_strength)
        if strength <= 0.0:
            return x

        rep = complex_to_prior_representation(x, self.domain)
        rep_scaled, rep_min, dynamic = scale_representation(rep)
        target_shape = rep_scaled.shape[-2:]
        model_input = self._to_model_channels(rep_scaled)
        if target_shape != (int(cfg.image_size), int(cfg.image_size)):
            model_input = F.interpolate(
                model_input,
                size=(int(cfg.image_size), int(cfg.image_size)),
                mode="bilinear",
                align_corners=False,
            )
        sigma = torch.full((rep.shape[0],), strength, dtype=rep.dtype, device=model_input.device)
        vec_t = torch.full((rep.shape[0],), int(max(0, min(999, round((1.0 - strength) * 999)))), device=model_input.device, dtype=torch.long)
        with torch.no_grad():
            out = self.diffusion.p_sample(
                self.model,
                model_input,
                vec_t,
                clip_denoised=True,
                denoised_fn=None,
                cond_fn=None,
            )
            rep_out_scaled = out["pred_xstart"]
        if rep_out_scaled.shape[-2:] != target_shape:
            rep_out_scaled = F.interpolate(rep_out_scaled, size=target_shape, mode="bilinear", align_corners=False)
        rep_out_scaled = self._from_model_channels(rep_out_scaled, rep.shape[1]).clamp(0.0, 1.0)
        rep_out = unscale_representation(rep_out_scaled.to(rep.device, dtype=rep.dtype), rep_min, dynamic)
        alpha = min(max(strength, 0.0), 0.10)
        rep_out = (1.0 - alpha) * rep + alpha * rep_out
        return prior_representation_to_complex(rep_out, self.domain, x.dtype)
