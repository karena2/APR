from __future__ import annotations

import unittest

from rebuttal_baselines.run_difffpr_cdp_ddpm_tuning_5x1 import (
    DEFAULT_MANIFEST,
    EXPECTED_CANDIDATES,
    command_for_candidate,
    load_manifest,
    selection_key,
)
from rebuttal_baselines.run_difffpr_cdp_tuning_5x1 import selected_training_paths


class DiffFPRCDPDDPMTuningProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = load_manifest(DEFAULT_MANIFEST)

    def test_grid_is_two_released_ddpm_candidates(self) -> None:
        observed = tuple(
            (candidate["id"], candidate["inner_raar_steps"])
            for candidate in self.manifest["candidates"]
        )
        self.assertEqual(observed, EXPECTED_CANDIDATES)
        self.assertEqual(
            self.manifest["fixed_inference"]["sampling_mode"],
            "released_code_ddpm",
        )

    def test_commands_use_only_five_training_images_and_seed_101(self) -> None:
        self.assertEqual(len(selected_training_paths(self.manifest)), 5)
        for candidate in self.manifest["candidates"]:
            command = command_for_candidate(self.manifest, candidate, "python")
            self.assertEqual(command[command.index("--split") + 1], "train")
            self.assertEqual(command[command.index("--max-samples") + 1], "5")
            self.assertEqual(command[command.index("--seed") + 1], "101")
            self.assertEqual(
                command[command.index("--sampling-mode") + 1],
                "released_code_ddpm",
            )
            self.assertEqual(command[command.index("--diffusion-steps") + 1], "1000")

    def test_selection_key_prefers_mean_then_stability_then_compute(self) -> None:
        base = {
            "candidate_id": "B",
            "mean_phase_psnr_db": 25.0,
            "reconstructions_below_20_db": 0,
            "operator_evaluations_per_image": 4000,
        }
        better = {**base, "candidate_id": "A", "mean_phase_psnr_db": 25.1}
        unstable = {**base, "candidate_id": "A", "reconstructions_below_20_db": 1}
        self.assertLess(selection_key(better), selection_key(base))
        self.assertGreater(selection_key(unstable), selection_key(base))


if __name__ == "__main__":
    unittest.main()
