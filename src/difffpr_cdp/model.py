from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .guided_diffusion.script_util import (
    create_model_and_diffusion,
    model_and_diffusion_defaults,
)


UPSTREAM_REPOSITORY = "https://github.com/Chilie/DiffFPR"
UPSTREAM_COMMIT = "a45ffe58f18fed8a63d3446600424e2b08733524"
OFFICIAL_FFHQ_CHECKPOINT_SHA256 = (
    "81d535743156ec6be34d8668e6920da94f0614074d7793a16c8fa9e306237faa"
)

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


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint(path: Path) -> str:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    observed = sha256_file(path)
    if observed != OFFICIAL_FFHQ_CHECKPOINT_SHA256:
        raise ValueError(
            "Checkpoint SHA-256 mismatch: expected "
            f"{OFFICIAL_FFHQ_CHECKPOINT_SHA256}, observed {observed}."
        )
    return observed


def official_model_kwargs() -> dict[str, Any]:
    values = model_and_diffusion_defaults()
    values.update(OFFICIAL_FFHQ_MODEL_OVERRIDES)
    return values


def _state_dict(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if isinstance(payload.get(key), dict):
                payload = payload[key]
                break
    if not isinstance(payload, dict) or not payload:
        raise TypeError("Checkpoint does not contain a non-empty state dict.")
    result: dict[str, torch.Tensor] = {}
    for key, value in payload.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError("Checkpoint contains a non-tensor state-dict entry.")
        result[key.removeprefix("module.")] = value
    return result


@dataclass
class ModelBundle:
    model: torch.nn.Module
    diffusion: Any
    checkpoint_path: Path
    checkpoint_sha256: str


def load_official_bundle(checkpoint: Path, device: torch.device) -> ModelBundle:
    checkpoint = checkpoint.expanduser().resolve()
    checkpoint_hash = verify_checkpoint(checkpoint)
    model, diffusion = create_model_and_diffusion(**official_model_kwargs())
    # Never fall back to unrestricted pickle deserialization.  The package
    # requires a PyTorch release with weights_only support and verifies the
    # complete file hash before reaching this line.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(_state_dict(payload), strict=True)
    model.eval().requires_grad_(False)
    model.to(device=device, dtype=torch.float32)
    return ModelBundle(model, diffusion, checkpoint, checkpoint_hash)
