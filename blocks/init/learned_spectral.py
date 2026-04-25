from __future__ import annotations

from pathlib import Path

import torch

from blocks.init.base import INITIALIZER_REGISTRY, Initializer
from blocks.init.truncated_spectral import _normalize_batch_vectors, _project_unit_modulus
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator


def _is_configured_path(path: str) -> bool:
    return str(path).strip().lower() not in {"", "none", "null"}


def _measurement_input(y: torch.Tensor, cfg: CDPConfig) -> torch.Tensor:
    eps = float(cfg.eps)
    bsz = y.shape[0]
    y_pos = y.clamp_min(0.0)
    mean_y = y_pos.reshape(bsz, -1).mean(dim=1).view(bsz, 1, 1, 1).clamp_min(eps)
    mode = str(cfg.init_learned_input).lower()
    if mode == "log_intensity":
        return torch.log1p(y_pos / mean_y)
    if mode == "sqrt_intensity":
        return torch.sqrt(y_pos + eps) / torch.sqrt(mean_y + eps)
    if mode == "intensity":
        return y_pos / mean_y
    raise ValueError(
        f"Unknown init_learned_input '{cfg.init_learned_input}'. "
        "Expected one of {'log_intensity', 'sqrt_intensity', 'intensity'}."
    )


def _complex_from_model_output(output: torch.Tensor, operator: CDPOperator) -> torch.Tensor:
    bsz = output.shape[0]
    n = operator.n
    if torch.is_complex(output):
        return output.reshape(bsz, -1).to(device=operator.device, dtype=operator.cdtype)

    out = output.to(device=operator.device, dtype=operator.dtype)
    if out.ndim == 4 and out.shape[1] == 2:
        return torch.complex(out[:, 0], out[:, 1]).reshape(bsz, -1).to(operator.cdtype)
    if out.ndim == 4 and out.shape[-1] == 2:
        return torch.complex(out[..., 0], out[..., 1]).reshape(bsz, -1).to(operator.cdtype)
    if out.ndim == 2 and out.shape[1] == 2 * n * n:
        real, imag = torch.chunk(out, chunks=2, dim=1)
        return torch.complex(real, imag).reshape(bsz, -1).to(operator.cdtype)
    if out.ndim == 4 and out.shape[1] == 1:
        phase = out[:, 0]
    elif out.ndim == 3:
        phase = out
    elif out.ndim == 2 and out.shape[1] == n * n:
        phase = out.reshape(bsz, n, n)
    else:
        raise ValueError(
            "learned_spectral model output must be complex, real/imag with two channels, "
            "or a phase map with shape (B, 1, N, N), (B, N, N), or (B, N*N)."
        )
    return torch.exp(1j * phase).reshape(bsz, -1).to(operator.cdtype)


def _load_torchscript_model(path: str, device: torch.device):
    model_path = Path(path).expanduser()
    if not model_path.exists():
        raise FileNotFoundError(f"learned_spectral model not found: {model_path}")
    model = torch.jit.load(model_path.as_posix(), map_location=device)
    model.eval()
    return model.to(device)


@INITIALIZER_REGISTRY.register("learned_spectral")
class LearnedSpectralInitializer(Initializer):
    name = "learned_spectral"

    def build(self, y: torch.Tensor, operator: CDPOperator, cfg: CDPConfig) -> torch.Tensor:
        if not _is_configured_path(cfg.init_learned_model_path):
            raise ValueError("learned_spectral requires --init-learned-model-path pointing to a TorchScript model.")

        model = _load_torchscript_model(str(cfg.init_learned_model_path), operator.device)
        model_input = _measurement_input(y, cfg).to(device=operator.device, dtype=operator.dtype)

        with torch.no_grad():
            output = model(model_input)
        if isinstance(output, (tuple, list)):
            output = output[0]

        x = _complex_from_model_output(output, operator)
        eps = float(cfg.eps)
        x = _normalize_batch_vectors(x, eps)
        normest = torch.sqrt(y.reshape(y.shape[0], -1).clamp_min(0.0).mean(dim=1, keepdim=True).clamp_min(eps))
        x = x * normest.to(operator.cdtype)
        if cfg.init_project:
            x = _project_unit_modulus(x, eps)
        return x
