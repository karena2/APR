from __future__ import annotations

import unittest

import numpy as np
import torch

from baselines.B6F_difffpr_cdp import build_parser, diffusion_seed
from blocks.priors import PRIOR_REGISTRY
from blocks.reconstructors import RECONSTRUCTOR_REGISTRY
from blocks.reconstructors.difffpr_cdp.config import DiffFPRCDPConfig
from blocks.reconstructors.difffpr_cdp.model import (
    OFFICIAL_FFHQ_CHECKPOINT_SHA256,
    official_ffhq_model_kwargs,
)
from blocks.reconstructors.difffpr_cdp.projector import CDPRAARProjector
from blocks.reconstructors.difffpr_cdp.representation import (
    model_image_to_phase_object,
    phase_object_to_model_image,
)
from blocks.reconstructors.difffpr_cdp.sampler import (
    DiffFPRCDPSampler,
    make_timestep_schedule,
)
from blocks.solvers.common import project_unit_modulus
from core.operator_cdp import CDPOperator


class FakeDiffusion:
    def __init__(self):
        self.alphas_cumprod = np.linspace(0.9999, 0.001, 1000, dtype=np.float64)
        self.posterior_log_variance_clipped = np.log(
            np.linspace(1e-8, 1e-2, 1000, dtype=np.float64)
        )

    def p_mean_variance(
        self,
        model,
        latent,
        timestep,
        clip_denoised,
        denoised_fn,
        model_kwargs,
    ):
        del model, timestep, clip_denoised, denoised_fn, model_kwargs
        return {"pred_xstart": (0.1 * latent).clamp(-1.0, 1.0)}


def synthetic_operator(n: int = 8) -> tuple[CDPOperator, torch.Tensor]:
    dtype = torch.float32
    cdtype = torch.complex64
    masks = torch.zeros((1, n, n), dtype=dtype)
    operator = CDPOperator(
        masks=masks,
        dtype=dtype,
        cdtype=cdtype,
        device=torch.device("cpu"),
    )
    gray = torch.linspace(0.01, 0.99, n * n).reshape(1, -1)
    truth = torch.exp(1j * ((2.0 * torch.pi * gray) - torch.pi)).to(cdtype)
    return operator, truth


class DiffFPRCDPTests(unittest.TestCase):
    def test_official_ffhq_architecture_is_frozen(self):
        kwargs = official_ffhq_model_kwargs()
        expected = {
            "image_size": 256,
            "num_channels": 128,
            "num_res_blocks": 1,
            "num_head_channels": 64,
            "attention_resolutions": "16",
            "dropout": 0.1,
            "learn_sigma": True,
            "resblock_updown": True,
            "use_scale_shift_norm": True,
            "diffusion_steps": 1000,
            "noise_schedule": "linear",
        }
        for key, value in expected.items():
            self.assertEqual(kwargs[key], value, key)
        self.assertEqual(len(OFFICIAL_FFHQ_CHECKPOINT_SHA256), 64)

    def test_phase_representation_round_trip(self):
        _, truth = synthetic_operator(8)
        model_image = phase_object_to_model_image(truth, 8)
        recovered = model_image_to_phase_object(model_image, torch.complex64)
        self.assertEqual(tuple(model_image.shape), (1, 3, 8, 8))
        self.assertTrue(torch.allclose(recovered, truth, atol=2e-6, rtol=0.0))

    def test_cdp_raar_projection_uses_one_forward_and_adjoint_per_inner_step(self):
        operator, truth = synthetic_operator(8)
        y = operator.intensity(truth)
        operator.reset_counters()
        predicted = torch.zeros((1, 3, 8, 8), dtype=torch.float32)
        cfg = DiffFPRCDPConfig(
            checkpoint="unused.pt",
            image_size=8,
            inner_raar_steps=3,
            device="cpu",
        )
        result = CDPRAARProjector()(predicted, y, operator, cfg)
        counts = operator.snapshot_counters()
        self.assertEqual(counts["forward_calls"], 3)
        self.assertEqual(counts["adjoint_calls"], 3)
        self.assertEqual(tuple(result.phase_object.shape), (1, 64))
        self.assertTrue(torch.isfinite(result.phase_object).all())
        self.assertTrue(
            torch.allclose(
                result.phase_object.abs(),
                torch.ones_like(result.phase_object.abs()),
                atol=1e-5,
                rtol=0.0,
            )
        )

    def test_cdp_raar_inner_orbit_matches_algorithm_one(self):
        operator, truth = synthetic_operator(8)
        y = operator.intensity(truth)
        predicted = torch.linspace(-0.9, 0.9, 3 * 8 * 8).reshape(1, 3, 8, 8)
        cfg = DiffFPRCDPConfig(
            checkpoint="unused.pt",
            image_size=8,
            inner_raar_steps=2,
            raar_beta=0.63,
            device="cpu",
        )
        actual = CDPRAARProjector()(predicted, y, operator, cfg).phase_object

        x = model_image_to_phase_object(predicted, operator.cdtype)
        target = torch.sqrt(y.clamp_min(0.0))
        for _ in range(cfg.inner_raar_steps):
            field = operator.field(x)
            amplitude = field.abs()
            direction = torch.where(
                amplitude > cfg.eps,
                field / amplitude.clamp_min(cfg.eps),
                torch.ones_like(field),
            )
            projected_measurement = operator.field_adjoint(target * direction)
            reflected_measurement = 2.0 * projected_measurement - x
            reflected_object = (
                2.0 * project_unit_modulus(reflected_measurement, cfg.eps)
                - reflected_measurement
            )
            x = (
                cfg.raar_beta * 0.5 * (reflected_object + x)
                + (1.0 - cfg.raar_beta) * projected_measurement
            )
        expected = project_unit_modulus(x, cfg.eps)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=0.0))

    def test_two_step_sampler_is_deterministic_and_counts_cdp_calls(self):
        n = 256
        operator, truth = synthetic_operator(n)
        y = operator.intensity(truth)
        operator.reset_counters()
        cfg = DiffFPRCDPConfig(
            checkpoint="unused.pt",
            image_size=n,
            diffusion_steps=2,
            inner_raar_steps=1,
            sampling_mode="paper_ddim",
            device="cpu",
        )
        sampler = DiffFPRCDPSampler(torch.nn.Identity(), FakeDiffusion())
        generator = torch.Generator().manual_seed(123)
        events: list[dict[str, object]] = []
        first, metadata = sampler.sample(
            y,
            operator,
            cfg,
            generator=generator,
            callback=events.append,
        )
        self.assertEqual(operator.snapshot_counters()["operator_evaluations"], 4)
        self.assertEqual(metadata["denoiser_evaluations"], 2)
        self.assertEqual(len(events), 2)

        operator.reset_counters()
        second, _ = sampler.sample(
            y,
            operator,
            cfg,
            generator=torch.Generator().manual_seed(123),
        )
        self.assertTrue(torch.equal(first, second))

    def test_paper_schedule_supports_reduced_steps(self):
        self.assertEqual(make_timestep_schedule(2), [999, 0])
        schedule = make_timestep_schedule(500)
        self.assertEqual(len(schedule), 500)
        self.assertEqual(schedule[0], 999)
        self.assertEqual(schedule[-1], 0)

    def test_paper_ddim_transition_matches_closed_form(self):
        diffusion = FakeDiffusion()
        sampler = DiffFPRCDPSampler(torch.nn.Identity(), diffusion)
        latent = torch.full((1, 3, 2, 2), 0.4)
        predicted = torch.full_like(latent, 0.1)
        corrected = torch.full_like(latent, 0.2)
        timestep = torch.tensor([999], dtype=torch.long)
        actual = sampler._paper_ddim_transition(
            latent,
            predicted,
            corrected,
            timestep,
            previous_timestep=500,
        )
        alpha_t = torch.tensor(float(diffusion.alphas_cumprod[999]))
        alpha_previous = torch.tensor(float(diffusion.alphas_cumprod[500]))
        predicted_noise = (
            latent - torch.sqrt(alpha_t) * predicted
        ) / torch.sqrt(1.0 - alpha_t)
        expected = (
            torch.sqrt(alpha_previous) * corrected
            + torch.sqrt(1.0 - alpha_previous) * predicted_noise
        )
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7, rtol=0.0))

    def test_released_ddpm_transition_matches_published_code_formula(self):
        diffusion = FakeDiffusion()
        sampler = DiffFPRCDPSampler(torch.nn.Identity(), diffusion)
        corrected = torch.full((1, 3, 2, 2), 0.2)
        timestep = torch.tensor([700], dtype=torch.long)
        actual = sampler._released_code_ddpm_transition(
            corrected,
            timestep,
            torch.Generator().manual_seed(77),
        )
        alpha_t = torch.tensor(float(diffusion.alphas_cumprod[700]))
        variance = torch.tensor(
            float(np.exp(diffusion.posterior_log_variance_clipped[700]))
        )
        noise = torch.randn(
            corrected.shape,
            generator=torch.Generator().manual_seed(77),
        )
        expected = torch.sqrt(alpha_t) * corrected + torch.sqrt(variance) * noise
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7, rtol=0.0))

    def test_released_code_mode_rejects_nonconsecutive_schedule(self):
        cfg = DiffFPRCDPConfig(
            checkpoint="unused.pt",
            diffusion_steps=500,
            sampling_mode="released_code_ddpm",
            device="cpu",
        )
        with self.assertRaisesRegex(ValueError, "requires diffusion_steps=1000"):
            cfg.validate()

    def test_new_reconstructor_does_not_replace_historical_prior(self):
        historical = PRIOR_REGISTRY.build("difffpr")
        current = RECONSTRUCTOR_REGISTRY.build("difffpr_cdp")
        self.assertEqual(historical.name, "difffpr")
        self.assertEqual(current.name, "difffpr_cdp")

    def test_runner_exposes_required_protocol_flags(self):
        options = build_parser()._option_string_actions
        for flag in (
            "--checkpoint",
            "--diffusion-steps",
            "--inner-raar-steps",
            "--raar-beta",
            "--sampling-mode",
            "--num-masks",
            "--mask-design",
            "--snr-db",
            "--dry-run",
        ):
            self.assertIn(flag, options)

    def test_diffusion_seed_is_chunking_independent(self):
        expected = diffusion_seed(101, 17)
        self.assertEqual(expected, diffusion_seed(101, 17))
        self.assertNotEqual(expected, diffusion_seed(101, 18))
        self.assertNotEqual(expected, diffusion_seed(202, 17))


if __name__ == "__main__":
    unittest.main()
