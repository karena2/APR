from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from blocks.difffpr_guided_diffusion.script_util import (
    create_model_and_diffusion,
    model_and_diffusion_defaults,
)


UPSTREAM_REPOSITORY = "https://github.com/Chilie/DiffFPR"
UPSTREAM_COMMIT = "a45ffe58f18fed8a63d3446600424e2b08733524"
OFFICIAL_FFHQ_CHECKPOINT_SHA256 = (
    "81d535743156ec6be34d8668e6920da94f0614074d7793a16c8fa9e306237faa"
)

# These values come from utils/utils_model.py:create_argparser() in the
# audited upstream commit.  Several do not affect parameter shapes, so strict
# state-dict loading alone is not enough to catch an incorrect configuration.
OFFICIAL_FFHQ_MODEL_OVERRIDES: dict[str, Any] = {
    "image_size": 256,
    "num_channels": 128,
    "num_res_blocks": 1,
    "num_head_channels": 64,
    "num_heads": 4,
    "num_heads_upsample": -1,
    "attention_resolutions": "16",
    "channel_mult": "",
    "dropout": 0.1,
    "class_cond": False,
    "learn_sigma": True,
    "diffusion_steps": 1000,
    "noise_schedule": "linear",
    "timestep_respacing": "",
    "use_kl": False,
    "predict_xstart": False,
    "rescale_timesteps": False,
    "rescale_learned_sigmas": False,
    "use_checkpoint": False,
    "use_scale_shift_norm": True,
    "resblock_updown": True,
    "use_fp16": False,
    "use_new_attention_order": False,
}


def official_ffhq_model_kwargs() -> dict[str, Any]:
    kwargs = model_and_diffusion_defaults()
    kwargs.update(OFFICIAL_FFHQ_MODEL_OVERRIDES)
    return kwargs


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            nested = payload.get(key)
            if isinstance(nested, dict):
                payload = nested
                break
    if not isinstance(payload, dict) or not payload:
        raise TypeError("DiffFPR checkpoint does not contain a non-empty state dict.")
    state_dict: dict[str, torch.Tensor] = {}
    for key, value in payload.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError("DiffFPR state dict contains non-tensor entries.")
        normalized = key[7:] if key.startswith("module.") else key
        state_dict[normalized] = value
    return state_dict


@dataclass
class DiffFPRModelBundle:
    model: torch.nn.Module
    diffusion: Any
    checkpoint_path: Path
    checkpoint_sha256: str


def load_official_ffhq_bundle(
    checkpoint: Path,
    device: torch.device,
) -> DiffFPRModelBundle:
    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(
            "Missing DiffFPR FFHQ checkpoint: "
            f"{checkpoint}. Download ffhq_10m.pt from the official DiffFPR "
            "README and pass it with --checkpoint."
        )

    checkpoint_sha256 = sha256_file(checkpoint)
    if checkpoint_sha256 != OFFICIAL_FFHQ_CHECKPOINT_SHA256:
        raise ValueError(
            "DiffFPR checkpoint hash mismatch. The selected file is not the "
            "frozen ffhq_10m.pt used by this integration: "
            f"expected {OFFICIAL_FFHQ_CHECKPOINT_SHA256}, got "
            f"{checkpoint_sha256}."
        )
    model, diffusion = create_model_and_diffusion(**official_ffhq_model_kwargs())
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch < 2.0
        payload = torch.load(checkpoint, map_location="cpu")
    state_dict = _extract_state_dict(payload)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.requires_grad_(False)
    model.to(device=device, dtype=torch.float32)
    return DiffFPRModelBundle(
        model=model,
        diffusion=diffusion,
        checkpoint_path=checkpoint,
        checkpoint_sha256=checkpoint_sha256,
    )
