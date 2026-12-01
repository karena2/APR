from __future__ import annotations

import unittest

from rebuttal_baselines.run_difffpr_cdp_ddpm_table2_col1 import (
    DEFAULT_MANIFEST,
    chunk_ranges,
    command_for_chunk,
    load_manifest,
    selected_paths,
)


class DiffFPRDDPMTable2Column1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = load_manifest(DEFAULT_MANIFEST)

    def test_exact_paper_column_one_bank(self) -> None:
        paths = selected_paths(self.manifest)
        self.assertEqual(len(paths), 500)
        self.assertEqual(paths[0].name, "00000.png")
        self.assertEqual(paths[-1].name, "00499.png")

    def test_exact_measurement_condition(self) -> None:
        measurement = self.manifest["measurement"]
        self.assertEqual(measurement["image_size"], 256)
        self.assertEqual(measurement["num_masks"], 1)
        self.assertEqual(measurement["mask_design"], "uniform_phase")
        self.assertEqual(measurement["snr_db"], 30.0)
        self.assertEqual(measurement["base_seed"], 0)

    def test_full_released_ddpm_is_frozen(self) -> None:
        inference = self.manifest["inference"]
        self.assertEqual(inference["sampling_mode"], "released_code_ddpm")
        self.assertEqual(inference["diffusion_steps"], 1000)
        self.assertEqual(inference["inner_raar_steps"], 1)
        self.assertEqual(inference["raar_beta"], 0.75)
        self.assertEqual(inference["diffusion_restarts_per_image"], 1)
        self.assertFalse(inference["oracle_restart_selection"])

    def test_chunking_preserves_global_indices_and_seed(self) -> None:
        ranges = chunk_ranges(self.manifest)
        self.assertEqual(len(ranges), 20)
        self.assertEqual(ranges[0], (0, 25))
        self.assertEqual(ranges[-1], (475, 500))
        command, _ = command_for_chunk(self.manifest, 475, 500, "python")
        self.assertEqual(command[command.index("--start-index") + 1], "475")
        self.assertEqual(command[command.index("--max-samples") + 1], "25")
        self.assertEqual(command[command.index("--seed") + 1], "0")


if __name__ == "__main__":
    unittest.main()
