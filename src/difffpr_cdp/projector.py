from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import DiffFPRCDPConfig
from .operator import CDPOperator
from .representation import (
    model_image_to_phase_object,
    phase_object_to_model_image,
    project_unit_modulus,
)


@dataclass
class ProjectionResult:
    model_image: torch.Tensor
    phase_object: torch.Tensor


class CDPRAARProjector:
    """Replace DiffFPR's native Fourier projector by matched CDP guidance."""

    def __call__(
        self,
        predicted_clean: torch.Tensor,
        y: torch.Tensor,
        operator: CDPOperator,
        cfg: DiffFPRCDPConfig,
    ) -> ProjectionResult:
        x = model_image_to_phase_object(predicted_clean, operator.cdtype)
        target_amplitude = torch.sqrt(y.clamp_min(0.0))
        for _ in range(cfg.inner_raar_steps):
            field = operator.field(x)
            amplitude = field.abs()
            direction = torch.where(
                amplitude > cfg.eps,
                field / amplitude.clamp_min(cfg.eps),
                torch.ones_like(field),
            )
            measurement_projection = operator.field_adjoint(
                target_amplitude.to(field.real.dtype) * direction
            )
            reflected_measurement = 2.0 * measurement_projection - x
            reflected_object = (
                2.0 * project_unit_modulus(reflected_measurement, cfg.eps)
                - reflected_measurement
            )
            x = (
                cfg.raar_beta * 0.5 * (reflected_object + x)
                + (1.0 - cfg.raar_beta) * measurement_projection
            )
        phase_object = project_unit_modulus(x, cfg.eps)
        return ProjectionResult(
            model_image=phase_object_to_model_image(phase_object, cfg.image_size),
            phase_object=phase_object,
        )
