from __future__ import annotations

import unittest

from rebuttal_baselines.run_difffpr_cdp_ddpm_20x3 import (
    DEFAULT_MANIFEST,
    EXPECTED_DEVICE_NAME,
    command_for_seed,
    hardware_audit,
    load_manifest,
)
from rebuttal_baselines.run_difffpr_cdp_20x3 import selected_paths


class DiffFPRCDPDDPM20x3ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = load_manifest(DEFAULT_MANIFEST)

    def test_final_setting_is_frozen_from_train_selection(self) -> None:
        self.assertEqual(
            self.manifest["selection_provenance"]["selected_candidate"],
            "DDPM_T1000_R1",
        )
        self.assertEqual(
            self.manifest["inference"]["sampling_mode"],
            "released_code_ddpm",
        )
        self.assertEqual(self.manifest["inference"]["diffusion_steps"], 1000)
        self.assertEqual(self.manifest["inference"]["inner_raar_steps"], 1)

    def test_evaluation_bank_and_seeds_match_r3(self) -> None:
        paths = selected_paths(self.manifest)
        self.assertEqual(len(paths), 20)
        self.assertEqual(paths[0].name, "00600.png")
        self.assertEqual(paths[-1].name, "00619.png")
        self.assertEqual(self.manifest["measurement"]["seeds"], [101, 202, 303])

    def test_commands_use_frozen_ddpm_setting(self) -> None:
        for seed in (101, 202, 303):
            command, _ = command_for_seed(self.manifest, seed, "python")
            self.assertEqual(command[command.index("--seed") + 1], str(seed))
            self.assertEqual(
                command[command.index("--sampling-mode") + 1],
                "released_code_ddpm",
            )
            self.assertEqual(command[command.index("--diffusion-steps") + 1], "1000")
            self.assertEqual(command[command.index("--inner-raar-steps") + 1], "1")

    def test_hardware_audit_does_not_discard_non_3090_metrics(self) -> None:
        matching = hardware_audit(
            {"seed_101": {"device_name": EXPECTED_DEVICE_NAME}}
        )
        other = hardware_audit(
            {"seed_101": {"device_name": "NVIDIA RTX PRO 6000 Blackwell"}}
        )
        self.assertTrue(matching["directly_comparable_to_r3_timing"])
        self.assertFalse(other["directly_comparable_to_r3_timing"])


if __name__ == "__main__":
    unittest.main()
