from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from .config import DiffFPRCDPConfig
from .operator import CDPOperator
from .projector import CDPRAARProjector


ProgressCallback = Callable[[dict[str, Any]], None]


def make_timestep_schedule(num_steps: int, training_steps: int = 1000) -> list[int]:
    if not 1 <= num_steps <= training_steps:
        raise ValueError("num_steps must lie in [1, training_steps].")
    if num_steps == 1:
        return [training_steps - 1]
    # Match the canonical implementation's rounding for every supported
    # respacing, not only for the frozen 1000-step Table-2 schedule.
    schedule = torch.linspace(
        0,
        training_steps - 1,
        num_steps,
        dtype=torch.float64,
    ).round().to(torch.long)
    schedule = torch.unique_consecutive(schedule).flip(0).tolist()
    if len(schedule) != num_steps:
        raise RuntimeError("Timestep rounding produced duplicate entries.")
    return [int(value) for value in schedule]


def _extract(values: Any, timestep: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=torch.float32, device=timestep.device)
    value = tensor.gather(0, timestep)
    return value.reshape(value.shape[0], *([1] * (len(shape) - 1)))


def _randn_like(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    return torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)


class DiffFPRCDPSampler:
    def __init__(self, model: torch.nn.Module, diffusion: Any):
        self.model = model
        self.diffusion = diffusion
        self.projector = CDPRAARProjector()
        self._cache: dict[tuple[str, str], torch.Tensor] = {}

    def _values(self, name: str, device: torch.device) -> torch.Tensor:
        key = (name, str(device))
        if key not in self._cache:
            self._cache[key] = torch.as_tensor(
                getattr(self.diffusion, name), dtype=torch.float32, device=device
            )
        return self._cache[key]

    def _predict_clean(
        self, latent: torch.Tensor, timestep: torch.Tensor
    ) -> torch.Tensor:
        return self.diffusion.p_mean_variance(
            self.model,
            latent,
            timestep,
            clip_denoised=True,
            denoised_fn=None,
            model_kwargs=None,
        )["pred_xstart"]

    def _paper_ddim_transition(
        self,
        latent: torch.Tensor,
        predicted_clean: torch.Tensor,
        corrected_clean: torch.Tensor,
        timestep: torch.Tensor,
        previous_timestep: int,
    ) -> torch.Tensor:
        alpha_t = _extract(self._values("alphas_cumprod", latent.device), timestep, latent.shape)
        if previous_timestep < 0:
            alpha_previous = torch.ones_like(alpha_t)
        else:
            previous = torch.full_like(timestep, previous_timestep)
            alpha_previous = _extract(
                self._values("alphas_cumprod", latent.device), previous, latent.shape
            )
        noise = (latent - torch.sqrt(alpha_t) * predicted_clean) / torch.sqrt(
            (1.0 - alpha_t).clamp_min(1e-12)
        )
        return (
            torch.sqrt(alpha_previous) * corrected_clean
            + torch.sqrt((1.0 - alpha_previous).clamp_min(0.0)) * noise
        )

    def _released_code_ddpm_transition(
        self,
        corrected_clean: torch.Tensor,
        timestep: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        alpha_t = _extract(
            self._values("alphas_cumprod", corrected_clean.device),
            timestep,
            corrected_clean.shape,
        )
        log_variance = _extract(
            self._values("posterior_log_variance_clipped", corrected_clean.device),
            timestep,
            corrected_clean.shape,
        )
        nonzero = (timestep != 0).to(corrected_clean.dtype).reshape(
            timestep.shape[0], *([1] * (corrected_clean.ndim - 1))
        )
        return (
            torch.sqrt(alpha_t) * corrected_clean
            + nonzero
            * torch.exp(0.5 * log_variance)
            * _randn_like(corrected_clean, generator)
        )

    @torch.no_grad()
    def sample(
        self,
        y: torch.Tensor,
        operator: CDPOperator,
        cfg: DiffFPRCDPConfig,
        generator: torch.Generator,
        callback: ProgressCallback | None = None,
    ) -> torch.Tensor:
        # The CLI validates this configuration before model loading, but the
        # public programmatic API must enforce the same frozen constraints.
        cfg.validate()
        latent = torch.randn(
            (y.shape[0], 3, cfg.image_size, cfg.image_size),
            dtype=torch.float32,
            device=operator.device,
            generator=generator,
        )
        schedule = make_timestep_schedule(cfg.diffusion_steps)
        final_phase: torch.Tensor | None = None
        for offset, timestep_value in enumerate(schedule):
            previous_timestep = schedule[offset + 1] if offset + 1 < len(schedule) else -1
            timestep = torch.full(
                (y.shape[0],), timestep_value, dtype=torch.long, device=latent.device
            )
            predicted_clean = self._predict_clean(latent, timestep)
            projection = self.projector(predicted_clean, y, operator, cfg)
            final_phase = projection.phase_object
            alpha_t = _extract(
                self._values("alphas_cumprod", latent.device), timestep, latent.shape
            )
            damping = torch.sqrt(alpha_t)
            corrected_clean = (
                (1.0 - damping) * predicted_clean + damping * projection.model_image
            )
            if cfg.sampling_mode == "paper_ddim":
                latent = self._paper_ddim_transition(
                    latent,
                    predicted_clean,
                    corrected_clean,
                    timestep,
                    previous_timestep,
                )
            else:
                latent = self._released_code_ddpm_transition(
                    corrected_clean, timestep, generator
                )
            if callback is not None:
                callback(
                    {
                        "iteration": offset + 1,
                        "total_iterations": len(schedule),
                        "timestep": timestep_value,
                        "x": final_phase,
                    }
                )
        if final_phase is None:
            raise RuntimeError("Sampling produced no reconstruction.")
        return final_phase
