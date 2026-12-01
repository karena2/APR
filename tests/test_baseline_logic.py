from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from baselines.unrolled_common import (
    UnrolledAmplitudeFlowNet,
    _checkpoint_config_matches,
    _hash_path_bank,
    build_training_provenance,
    require_eval_checkpoint,
    save_checkpoint,
    validate_rebuttal_training_protocol,
)
from blocks.likelihoods.amplitude import AmplitudeLikelihood
from blocks.likelihoods.gaussian import GaussianIntensityLikelihood
from blocks.priors.drunet_legacy import DRUNetLegacyPrior
from blocks.solvers.on_red import OnlineREDSolver
from blocks.solvers.raar import RAARSolver
from blocks.solvers.wirtinger_flow import WirtingerFlowSolver
from config.schema import CDPConfig
from core.operator_cdp import CDPOperator
from utils.prior_repr import (
    complex_to_prior_representation,
    prior_representation_to_complex,
    scale_representation,
    unscale_representation,
)
from utils.baseline_instrumentation import (
    BaselineRunTracker,
    normalize_failure,
    summarize_instrumentation,
    successful_run_fields,
)


def synthetic_problem(n: int = 8):
    device = torch.device("cpu")
    dtype = torch.float32
    cdtype = torch.complex64
    masks = torch.zeros((1, n, n), dtype=dtype)
    operator = CDPOperator(masks, dtype=dtype, cdtype=cdtype, device=device)

    generator = torch.Generator().manual_seed(17)
    true_phase = 2.0 * torch.pi * torch.rand((1, n * n), generator=generator)
    init_phase = 2.0 * torch.pi * torch.rand((1, n * n), generator=generator)
    x_true = torch.exp(1j * true_phase).to(cdtype)
    x_init = torch.exp(1j * init_phase).to(cdtype)
    y = operator.intensity(x_true)
    return operator, x_init, y


class BaselineLogicTests(unittest.TestCase):
    def test_training_provenance_bank_hash_has_repository_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.png"
            path.write_bytes(b"synthetic image bytes")
            digest = _hash_path_bank([path])
        self.assertEqual(len(digest), 64)

    def test_training_provenance_builds_after_training(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            train_path = Path(temp_dir) / "train.png"
            selection_path = Path(temp_dir) / "selection.png"
            train_path.write_bytes(b"train")
            selection_path.write_bytes(b"selection")
            args = self._rebuttal_protocol_args(
                train_start_index=0,
                max_train_samples=5000,
                num_layers=12,
                hidden_channels=32,
                unrolled_denoiser="small",
                init="truncated_spectral",
            )
            cfg = CDPConfig(
                image_size=8,
                num_masks=1,
                seed=101,
                device="cpu",
            )
            with (
                patch(
                    "baselines.unrolled_common.select_train_paths",
                    return_value=[train_path],
                ),
                patch(
                    "baselines.unrolled_common.select_selection_paths",
                    return_value=[selection_path],
                ),
                patch(
                    "baselines.unrolled_common.runtime_environment",
                    return_value={"device": "cpu"},
                ),
            ):
                metadata = build_training_provenance(
                    args,
                    cfg,
                    [{"epoch": 1.0, "selected_checkpoint": 1.0}],
                    torch.device("cpu"),
                    training_runtime_sec=1.0,
                )
        self.assertEqual(metadata["protocol"]["selection"]["selected_epochs"], [1])
        self.assertFalse(
            metadata["protocol"]["untouched_holdout"]["accessed_during_training"]
        )

    def test_twf_residual_convention_produces_a_descent_step(self):
        operator, x_init, y = synthetic_problem()
        cfg = CDPConfig(
            image_size=8,
            num_masks=1,
            step_size=0.002,
            amplitude_flow_gamma=1.0,
            snr_db=None,
            device="cpu",
        )
        likelihood = GaussianIntensityLikelihood()
        solver = WirtingerFlowSolver()
        state = solver.initialize(
            x_init, y, operator, likelihood, prior=None, cfg=cfg
        )
        loss_before = likelihood.loss(state.x, y, operator, cfg)
        x_before = state.x.detach().clone()
        state = solver.step(state, operator, likelihood, cfg)
        loss_after = likelihood.loss(state.x, y, operator, cfg)
        self.assertFalse(torch.equal(state.x, x_before))
        self.assertLess(float(loss_after), float(loss_before))

    def test_unrolled_trajectory_callback_preserves_default_output(self):
        operator, x, y = synthetic_problem()
        model = UnrolledAmplitudeFlowNet(
            image_size=8,
            num_layers=2,
            use_prior=False,
        )
        expected = model(y, operator, x, 1e-8)
        layers: list[int] = []
        actual = model(
            y,
            operator,
            x,
            1e-8,
            trajectory_callback=lambda layer, _: layers.append(layer),
        )
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(layers, [1, 2])

    def test_operator_instrumentation_counts_without_changing_outputs(self):
        operator, x, _ = synthetic_problem()
        operator.reset_counters()
        expected_field = operator.field(x)
        expected_adjoint = operator.field_adjoint(expected_field)
        self.assertEqual(
            operator.snapshot_counters(),
            {
                "forward_calls": 1,
                "adjoint_calls": 1,
                "operator_evaluations": 2,
            },
        )
        with operator.suspend_counting():
            actual_field = operator.field(x)
            actual_adjoint = operator.field_adjoint(actual_field)
        self.assertTrue(torch.equal(actual_field, expected_field))
        self.assertTrue(torch.equal(actual_adjoint, expected_adjoint))
        self.assertEqual(operator.snapshot_counters()["operator_evaluations"], 2)

    def test_baseline_tracker_excludes_diagnostic_operator_calls(self):
        operator, x, _ = synthetic_problem()
        tracker = BaselineRunTracker(operator, torch.device("cpu"))
        tracker.start()
        operator.field(x)
        with tracker.pause_diagnostics():
            operator.field(x)
        fields = successful_run_fields(tracker, prior_calls=3)
        self.assertEqual(fields["forward_calls"], 1)
        self.assertEqual(fields["adjoint_calls"], 0)
        self.assertEqual(fields["operator_evaluations"], 1)
        self.assertEqual(fields["prior_calls"], 3)
        self.assertIsNone(fields["peak_memory_mb"])
        self.assertGreaterEqual(fields["runtime_sec"], 0.0)
        self.assertEqual(fields["failure_type"], "")

    def test_failure_normalization_is_single_line(self):
        fields = normalize_failure(ValueError("bad\n configuration"))
        self.assertEqual(fields["failure_type"], "ValueError")
        self.assertEqual(fields["failure_reason"], "bad configuration")

    def test_nonfinite_endpoint_is_counted_as_failure(self):
        rows = [
            {
                "phase_psnr_db": float("nan"),
                "measurement_residual": 0.1,
                "failure_type": "",
                "failure_reason": "",
            }
        ]
        summary = summarize_instrumentation(rows)
        self.assertEqual(rows[0]["failure_type"], "NonFiniteResult")
        self.assertEqual(summary["num_failures"], 1)
        self.assertEqual(summary["failure_rate"], 1.0)

    def test_drunet_legacy_apply_preserves_previous_mixing_semantics(self):
        class HalfModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))

            def forward(self, x, sigma):
                del sigma
                return 0.5 * x

        _, x, _ = synthetic_problem()
        cfg = CDPConfig(
            image_size=8,
            prior_domain="phase",
            prior_strength=0.1,
            device="cpu",
        )
        prior = DRUNetLegacyPrior()
        prior.enabled = True
        prior.domain = "phase"
        prior.model = HalfModel()

        rep = complex_to_prior_representation(x, "phase")
        rep_scaled, rep_min, dynamic = scale_representation(rep)
        denoised_rep = unscale_representation(
            0.5 * rep_scaled,
            rep_min,
            dynamic,
        )
        expected_rep = 0.9 * rep + 0.1 * denoised_rep
        expected = prior_representation_to_complex(
            expected_rep,
            "phase",
            x.dtype,
        )
        actual = prior.apply(x, cfg)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))

    def test_original_online_red_prior_off_never_calls_denoiser(self):
        operator, x_init, y = synthetic_problem()
        cfg = CDPConfig(
            image_size=8,
            num_masks=1,
            step_size=0.1,
            prior_strength=0.0,
            device="cpu",
        )

        class ForbiddenPrior:
            def apply(self, x, cfg):
                del x, cfg
                raise AssertionError("prior-off RED must not call the denoiser")

        solver = OnlineREDSolver()
        state = solver.initialize(
            x_init,
            y,
            operator,
            AmplitudeLikelihood(),
            ForbiddenPrior(),
            cfg,
        )
        state = solver.step(state, operator, AmplitudeLikelihood(), cfg)
        self.assertEqual(state.metadata.get("prior_applications", 0), 0)
        self.assertFalse(state.metadata["on_red_prior_used"])

    def test_original_online_red_prior_on_is_counted(self):
        operator, x_init, y = synthetic_problem()
        cfg = CDPConfig(
            image_size=8,
            num_masks=1,
            step_size=0.1,
            prior_strength=0.01,
            prior_every=1,
            device="cpu",
        )

        class IdentityPrior:
            def apply(self, x, cfg):
                del cfg
                return x

        solver = OnlineREDSolver()
        state = solver.initialize(
            x_init, y, operator, AmplitudeLikelihood(), IdentityPrior(), cfg
        )
        state = solver.step(state, operator, AmplitudeLikelihood(), cfg)
        self.assertEqual(state.metadata["prior_applications"], 1)
        self.assertTrue(state.metadata["on_red_prior_used"])

    def test_original_raar_prior_hook_is_observable(self):
        operator, x_init, y = synthetic_problem()
        cfg = CDPConfig(image_size=8, prior_strength=0.01, device="cpu")

        class IdentityPrior:
            def apply(self, x, cfg):
                del cfg
                return x

        solver = RAARSolver()
        state = solver.initialize(
            x_init, y, operator, AmplitudeLikelihood(), IdentityPrior(), cfg
        )
        state = solver.apply_prior(state, IdentityPrior(), cfg)
        self.assertEqual(state.metadata["prior_applications"], 1)

    def test_eval_only_requires_a_loaded_checkpoint(self):
        with self.assertRaisesRegex(RuntimeError, "requires a compatible checkpoint"):
            require_eval_checkpoint(True, False, Path("missing.pt"))
        require_eval_checkpoint(False, False, Path("missing.pt"))
        require_eval_checkpoint(True, True, Path("loaded.pt"))

    def test_checkpoint_protocol_mismatch_is_rejected(self):
        requested = CDPConfig(
            image_size=256,
            num_masks=1,
            mask_type="uniform_phase",
            solver="unrolled_raf",
            prior="small",
            seed=101,
            snr_db=30.0,
            precision=32,
        )
        saved = asdict(requested)
        saved["num_masks"] = 4
        saved["seed"] = 0
        compatible, reason = _checkpoint_config_matches(
            {"config": saved},
            requested,
        )
        self.assertFalse(compatible)
        self.assertIn("num_masks", reason)
        self.assertIn("seed", reason)

    def test_checkpoint_initializer_and_depth_mismatch_are_rejected(self):
        requested = CDPConfig(
            init="truncated_spectral",
            image_size=256,
            num_masks=1,
            mask_type="uniform_phase",
            solver="unrolled_raf",
            prior="small",
            max_iters=12,
            seed=101,
            snr_db=30.0,
            precision=32,
        )
        saved = asdict(requested)
        saved["init"] = "bregman_spectral"
        saved["max_iters"] = 10
        compatible, reason = _checkpoint_config_matches(
            {"config": saved},
            requested,
        )
        self.assertFalse(compatible)
        self.assertIn("init", reason)
        self.assertIn("max_iters", reason)

    @staticmethod
    def _rebuttal_protocol_args(**overrides):
        values = {
            "train_split": "train",
            "selection_split": "validation",
            "selection_start_index": 500,
            "selection_max_samples": 25,
            "holdout_split": "validation",
            "holdout_start_index": 600,
            "holdout_max_samples": 50,
            "num_masks": 1,
            "eval_only": False,
            "split": "validation",
            "start_index": 500,
            "max_samples": 25,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_rebuttal_training_protocol_accepts_disjoint_banks(self):
        args = self._rebuttal_protocol_args()
        train_paths = [Path("data/ffhq256/train/000001.png")]
        selection_paths = [Path("data/ffhq256/validation/000501.png")]
        validate_rebuttal_training_protocol(args, train_paths, selection_paths)

    def test_rebuttal_training_protocol_rejects_holdout_access(self):
        args = self._rebuttal_protocol_args(start_index=600, max_samples=50)
        train_paths = [Path("data/ffhq256/train/000001.png")]
        selection_paths = [Path("data/ffhq256/validation/000501.png")]
        with self.assertRaisesRegex(ValueError, "must not evaluate.*holdout"):
            validate_rebuttal_training_protocol(args, train_paths, selection_paths)

    def test_rebuttal_training_protocol_rejects_noncomparable_masks(self):
        args = self._rebuttal_protocol_args(num_masks=4)
        train_paths = [Path("data/ffhq256/train/000001.png")]
        selection_paths = [Path("data/ffhq256/validation/000501.png")]
        with self.assertRaisesRegex(ValueError, "num_masks=4"):
            validate_rebuttal_training_protocol(args, train_paths, selection_paths)

    def test_rebuttal_training_protocol_rejects_bank_overlap(self):
        args = self._rebuttal_protocol_args()
        shared = Path("data/ffhq256/train/000001.png")
        with self.assertRaisesRegex(ValueError, "banks overlap"):
            validate_rebuttal_training_protocol(args, [shared], [shared])

    def test_checkpoint_sidecar_records_matching_sha256(self):
        model = torch.nn.Linear(2, 1)
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "checkpoint.pt"
            save_checkpoint(model, checkpoint, {"format_version": 2})
            sidecar = checkpoint.with_suffix(".pt.manifest.json")
            manifest = json.loads(sidecar.read_text(encoding="utf-8"))
            expected_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            self.assertEqual(manifest["checkpoint_sha256"], expected_hash)
            self.assertEqual(manifest["metadata"]["format_version"], 2)


if __name__ == "__main__":
    unittest.main()
