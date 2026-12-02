from __future__ import annotations

from dataclasses import dataclass

import torch

from blocks.reconstructors.difffpr_cdp.config import DiffFPRCDPConfig
from blocks.reconstructors.difffpr_cdp.representation import (
    model_image_to_phase_object,
    phase_object_to_model_image,
)
from blocks.solvers.common import project_unit_modulus
from core.operator_cdp import CDPOperator


@dataclass
class CDPProjectionResult:
    model_image: torch.Tensor
    phase_object: torch.Tensor


class CDPRAARProjector:
    """RAAR measurement guidance using the project's masked CDP operator.

    DiffFPR's original support/non-negativity projector is replaced by the
    unit-modulus object projector required by this benchmark.  For one mask,
    amplitude replacement followed by A^H is an exact unitary projection; for
    multiple masks it is the standard tight-frame backprojection guidance, not
    a metric projection onto the intersection of all magnitude constraints.
    """

    def __call__(
        self,
        predicted_clean: torch.Tensor,
        y: torch.Tensor,
        operator: CDPOperator,
        cfg: DiffFPRCDPConfig,
    ) -> CDPProjectionResult:
        x = model_image_to_phase_object(predicted_clean, operator.cdtype)
        target_amplitude = torch.sqrt(y.clamp_min(0.0))
        beta = float(cfg.raar_beta)
        eps = float(cfg.eps)

        for _ in range(int(cfg.inner_raar_steps)):
            field = operator.field(x)
            amplitude = field.abs()
            direction = torch.where(
                amplitude > eps,
                field / amplitude.clamp_min(eps),
                torch.ones_like(field),
            )
            projected_measurement = operator.field_adjoint(
                target_amplitude.to(field.real.dtype) * direction
            )
            reflected_measurement = 2.0 * projected_measurement - x
            reflected_object = (
                2.0 * project_unit_modulus(reflected_measurement, eps)
                - reflected_measurement
            )
            x = (
                beta * 0.5 * (reflected_object + x)
                + (1.0 - beta) * projected_measurement
            )

        # Algorithm 1 leaves the RAAR iterate unconstrained between inner
        # steps.  We return to the benchmark's phase-only representation only
        # after the complete inner block.
        phase_object = project_unit_modulus(x, eps)

        return CDPProjectionResult(
            model_image=phase_object_to_model_image(
                phase_object,
                cfg.image_size,
            ),
            phase_object=phase_object,
        )
