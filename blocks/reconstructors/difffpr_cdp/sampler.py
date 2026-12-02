from __future__ import annotations

from typing import Any, Sequence

import torch

from blocks.reconstructors.base import ProgressCallback
from blocks.reconstructors.difffpr_cdp.config import DiffFPRCDPConfig
from blocks.reconstructors.difffpr_cdp.projector import CDPRAARProjector
from core.operator_cdp import CDPOperator


def make_timestep_schedule(num_steps: int, training_steps: int = 1000) -> list[int]:
    """Return descending model timesteps, including both schedule endpoints."""

    num_steps = int(num_steps)
    training_steps = int(training_steps)
    if not 1 <= num_steps <= training_steps:
        raise ValueError("num_steps must lie in [1, training_steps].")
    if num_steps == 1:
        return [training_steps - 1]
    ascending = torch.linspace(
        0,
        training_steps - 1,
        num_steps,
        dtype=torch.float64,
    ).round().to(torch.long)
    schedule = torch.unique_consecutive(ascending).flip(0).tolist()
    if len(schedule) != num_steps:
        raise RuntimeError("Timestep rounding produced duplicate entries.")
    return [int(value) for value in schedule]


def _extract(values: Any, timestep: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=torch.float32, device=timestep.device)
    out = tensor.gather(0, timestep)
    return out.reshape(out.shape[0], *([1] * (len(shape) - 1)))


def _randn(
    shape: tuple[int, ...] | torch.Size,
    dtype: torch.dtype,
    device: torch.device,
    generator: torch.Generator | Sequence[torch.Generator],
) -> torch.Tensor:
    """Gaussian noise; a sequence of generators gives each batch element its own stream.

    With one generator per image, image ``i`` of a batch receives exactly the noise it
    would receive when sampled alone with ``generator[i]``.
    """

    if isinstance(generator, torch.Generator):
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)
    if len(generator) != shape[0]:
        raise ValueError(f"Expected {shape[0]} generators, got {len(generator)}.")
    return torch.cat(
        [
            torch.randn((1, *shape[1:]), dtype=dtype, device=device, generator=g)
            for g in generator
        ],
        dim=0,
    )


def _randn_like(
    x: torch.Tensor, generator: torch.Generator | Sequence[torch.Generator]
) -> torch.Tensor:
    return _randn(x.shape, x.dtype, x.device, generator)


class DiffFPRCDPSampler:
    """Algorithm 2 of DiffFPR with CDP RAAR as measurement guidance."""

    def __init__(
        self,
        model: torch.nn.Module,
        diffusion: Any,
        projector: CDPRAARProjector | None = None,
    ):
        self.model = model
        self.diffusion = diffusion
        self.projector = projector or CDPRAARProjector()
        self._schedule_tensor_cache: dict[tuple[str, str], torch.Tensor] = {}

    def _diffusion_values(
        self,
        name: str,
        device: torch.device,
    ) -> torch.Tensor:
        key = (name, str(device))
        if key not in self._schedule_tensor_cache:
            self._schedule_tensor_cache[key] = torch.as_tensor(
                getattr(self.diffusion, name),
                dtype=torch.float32,
                device=device,
            )
        return self._schedule_tensor_cache[key]

    def _predict_clean(
        self,
        latent: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        output = self.diffusion.p_mean_variance(
            self.model,
            latent,
            timestep,
            clip_denoised=True,
            denoised_fn=None,
            model_kwargs=None,
        )
        return output["pred_xstart"]

    def _paper_ddim_transition(
        self,
        latent: torch.Tensor,
        predicted_clean: torch.Tensor,
        corrected_clean: torch.Tensor,
        timestep: torch.Tensor,
        previous_timestep: int,
    ) -> torch.Tensor:
        alpha_values = self._diffusion_values(
            "alphas_cumprod",
            latent.device,
        )
        alpha_t = _extract(alpha_values, timestep, latent.shape)
        if previous_timestep < 0:
            alpha_previous = torch.ones_like(alpha_t)
        else:
            previous = torch.full_like(timestep, int(previous_timestep))
            alpha_previous = _extract(
                alpha_values,
                previous,
                latent.shape,
            )
        predicted_noise = (
            latent - torch.sqrt(alpha_t) * predicted_clean
        ) / torch.sqrt((1.0 - alpha_t).clamp_min(1e-12))
        return (
            torch.sqrt(alpha_previous) * corrected_clean
            + torch.sqrt((1.0 - alpha_previous).clamp_min(0.0))
            * predicted_noise
        )

    def _released_code_ddpm_transition(
        self,
        corrected_clean: torch.Tensor,
        timestep: torch.Tensor,
        generator: torch.Generator | Sequence[torch.Generator],
    ) -> torch.Tensor:
        """Compatibility transition used in upstream main_pr.py.

        This is intentionally secondary: the paper specifies DDIM, whereas the
        released script uses this modified DDPM update.
        """

        alpha_t = _extract(
            self._diffusion_values("alphas_cumprod", corrected_clean.device),
            timestep,
            corrected_clean.shape,
        )
        log_variance = _extract(
            self._diffusion_values(
                "posterior_log_variance_clipped",
                corrected_clean.device,
            ),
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
        *,
        generator: torch.Generator | Sequence[torch.Generator],
        callback: ProgressCallback | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        cfg.validate()
        batch_size = int(y.shape[0])
        latent = _randn(
            (batch_size, 3, cfg.image_size, cfg.image_size),
            torch.float32,
            operator.device,
            generator,
        )
        schedule = make_timestep_schedule(cfg.diffusion_steps)
        final_phase: torch.Tensor | None = None

        for offset, timestep_value in enumerate(schedule):
            previous_timestep = (
                schedule[offset + 1] if offset + 1 < len(schedule) else -1
            )
            timestep = torch.full(
                (batch_size,),
                int(timestep_value),
                dtype=torch.long,
                device=latent.device,
            )
            predicted_clean = self._predict_clean(latent, timestep)
            projection = self.projector(predicted_clean, y, operator, cfg)
            final_phase = projection.phase_object

            alpha_t = _extract(
                self._diffusion_values("alphas_cumprod", latent.device),
                timestep,
                latent.shape,
            )
            damping = torch.sqrt(alpha_t)
            corrected_clean = (
                (1.0 - damping) * predicted_clean
                + damping * projection.model_image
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
                    corrected_clean,
                    timestep,
                    generator,
                )

            if callback is not None:
                callback(
                    {
                        "iteration": offset + 1,
                        "total_iterations": len(schedule),
                        "timestep": int(timestep_value),
                        "previous_timestep": int(previous_timestep),
                        # Keep this as a device scalar; the runner converts it
                        # only at logged steps, avoiding a GPU sync per timestep.
                        "damping_weight": damping[0, 0, 0, 0],
                        "x": final_phase,
                    }
                )

        if final_phase is None:
            raise RuntimeError("DiffFPR sampling produced no reconstruction.")
        return final_phase, {
            "diffusion_steps": len(schedule),
            "denoiser_evaluations": len(schedule),
            "inner_raar_steps": int(cfg.inner_raar_steps),
            "sampling_mode": cfg.sampling_mode,
            "first_timestep": int(schedule[0]),
            "last_timestep": int(schedule[-1]),
        }
