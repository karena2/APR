from __future__ import annotations

import unittest

from rebuttal_baselines.run_difffpr_cdp_tuning_5x1 import (
    DEFAULT_MANIFEST,
    EXPECTED_CANDIDATES,
    command_for_candidate,
    load_manifest,
    selected_training_paths,
    selection_key,
)


class DiffFPRCDPTuningProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = load_manifest(DEFAULT_MANIFEST)

    def test_grid_is_paper_backed_and_single_seed(self) -> None:
        observed = tuple(
            (
                candidate["id"],
                candidate["diffusion_steps"],
                candidate["inner_raar_steps"],
            )
            for candidate in self.manifest["candidates"]
        )
        self.assertEqual(observed, EXPECTED_CANDIDATES)
        self.assertEqual(self.manifest["measurement"]["seed"], 101)

    def test_selection_bank_is_five_train_images(self) -> None:
        paths = selected_training_paths(self.manifest)
        self.assertEqual(len(paths), 5)
        self.assertTrue(all(path.parent.name == "train" for path in paths))

    def test_commands_never_request_validation(self) -> None:
        for candidate in self.manifest["candidates"]:
            command = command_for_candidate(self.manifest, candidate, "python")
            self.assertEqual(command[command.index("--split") + 1], "train")
            self.assertEqual(command[command.index("--max-samples") + 1], "5")
            self.assertEqual(command[command.index("--seed") + 1], "101")
            self.assertEqual(
                command[command.index("--diffusion-steps") + 1],
                str(candidate["diffusion_steps"]),
            )

    def test_selection_key_prefers_mean_then_failure_and_compute(self) -> None:
        base = {
            "candidate_id": "B",
            "mean_phase_psnr_db": 30.0,
            "reconstructions_below_20_db": 0,
            "operator_evaluations_per_image": 2000,
            "denoiser_evaluations_per_image": 1000,
        }
        higher_mean = {**base, "candidate_id": "A", "mean_phase_psnr_db": 30.1}
        more_failures = {
            **base,
            "candidate_id": "A",
            "reconstructions_below_20_db": 1,
        }
        self.assertLess(selection_key(higher_mean), selection_key(base))
        self.assertGreater(selection_key(more_failures), selection_key(base))


if __name__ == "__main__":
    unittest.main()
