from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rebuttal_baselines import run_difffpr_cdp_20x3 as protocol


class DiffFPRCDPProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = protocol.load_manifest()

    def test_manifest_freezes_required_confirmatory_protocol(self):
        self.assertEqual(self.manifest["data"]["start_index"], 600)
        self.assertEqual(self.manifest["data"]["num_samples"], 20)
        self.assertEqual(
            self.manifest["data"]["evaluation_role"],
            "confirmatory_holdout_no_selection_or_tuning",
        )
        self.assertEqual(self.manifest["measurement"]["seeds"], [101, 202, 303])
        self.assertEqual(self.manifest["measurement"]["image_size"], 256)
        self.assertEqual(self.manifest["measurement"]["num_masks"], 1)
        self.assertEqual(
            self.manifest["measurement"]["mask_design"], "uniform_phase"
        )
        self.assertEqual(self.manifest["measurement"]["snr_db"], 30.0)
        self.assertEqual(self.manifest["inference"]["diffusion_steps"], 1000)
        self.assertEqual(self.manifest["inference"]["sampling_mode"], "paper_ddim")
        self.assertEqual(self.manifest["inference"]["inner_raar_steps"], 1)
        self.assertEqual(self.manifest["inference"]["raar_beta"], 0.75)
        self.assertFalse(self.manifest["inference"]["oracle_restart_selection"])
        self.assertIn("documented as disjoint", self.manifest["disclosure"])
        self.assertIn("could not be independently", self.manifest["disclosure"])
        self.assertFalse(
            self.manifest["training_provenance"][
                "independently_cryptographically_verified"
            ]
        )

    def test_frozen_command_contains_every_required_flag(self):
        command, save_dir = protocol.command_for_seed(
            self.manifest, 202, "/environment/python"
        )
        paired = dict(zip(command[2:-1:2], command[3:-1:2]))
        # Boolean --no-save-figures is intentionally unpaired at the end.
        self.assertEqual(command[0], "/environment/python")
        self.assertEqual(paired["--start-index"], "600")
        self.assertEqual(paired["--max-samples"], "20")
        self.assertEqual(paired["--seed"], "202")
        self.assertEqual(paired["--image-size"], "256")
        self.assertEqual(paired["--num-masks"], "1")
        self.assertEqual(paired["--mask-design"], "uniform_phase")
        self.assertEqual(paired["--snr-db"], "30.0")
        self.assertEqual(paired["--diffusion-steps"], "1000")
        self.assertEqual(paired["--sampling-mode"], "paper_ddim")
        self.assertEqual(paired["--inner-raar-steps"], "1")
        self.assertEqual(paired["--raar-beta"], "0.75")
        self.assertIn("--no-save-figures", command)
        self.assertEqual(save_dir.name, "seed_202")

    def _write_completed_seed(
        self, manifest: dict, root: Path, seed: int
    ) -> None:
        manifest["output_root"] = root.as_posix()
        run_dir = root / f"seed_{seed}"
        run_dir.mkdir(parents=True)
        paths = protocol.selected_paths(manifest)
        fieldnames = [
            "sample_index",
            "image_path",
            "measurement_seed",
            "diffusion_seed",
            "phase_psnr_db",
            "runtime_sec",
            "iterations",
            "denoiser_evaluations",
            "inner_raar_steps",
            "sampling_mode",
            "forward_calls",
            "adjoint_calls",
            "operator_evaluations",
            "prior_calls",
            "peak_memory_mb",
            "failure_type",
            "failure_reason",
        ]
        rows = []
        for sample_index, path in enumerate(paths, start=600):
            rows.append(
                {
                    "sample_index": sample_index,
                    "image_path": path.relative_to(protocol.ROOT_DIR).as_posix(),
                    "measurement_seed": seed + sample_index,
                    "diffusion_seed": protocol.diffusion_seed(seed, sample_index),
                    "phase_psnr_db": 30.0 + (sample_index - 600) / 100.0,
                    "runtime_sec": 1.0,
                    "iterations": 1000,
                    "denoiser_evaluations": 1000,
                    "inner_raar_steps": 1,
                    "sampling_mode": "paper_ddim",
                    "forward_calls": 1000,
                    "adjoint_calls": 1000,
                    "operator_evaluations": 2000,
                    "prior_calls": 1000,
                    "peak_memory_mb": 512.0,
                    "failure_type": "",
                    "failure_reason": "",
                }
            )
        with (run_dir / "per_sample.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        report = {
            "baseline_id": "B6F",
            "baseline_name": "difffpr_cdp_adaptation",
            "config": {
                "checkpoint": str(
                    protocol.resolve_repo_path(manifest["checkpoint"]["path"])
                ),
                "image_size": 256,
                "diffusion_steps": 1000,
                "inner_raar_steps": 1,
                "raar_beta": 0.75,
                "sampling_mode": "paper_ddim",
                "device": "cuda",
                "eps": 1e-8,
            },
            "experiment": {
                "data_dir": manifest["data"]["root"],
                "split": "validation",
                "num_selected_images": 20,
                "num_masks": 1,
                "mask_design": "uniform_phase",
                "snr_db": 30.0,
                "measurement_seed": seed,
                "diffusion_restarts_per_image": 1,
                "oracle_restart_selection": False,
                "precision": 32,
            },
            "model_provenance": {
                "checkpoint_sha256": protocol.EXPECTED_CHECKPOINT_SHA256,
                "upstream_repository": protocol.EXPECTED_UPSTREAM_REPOSITORY,
                "upstream_commit": protocol.EXPECTED_UPSTREAM_COMMIT,
            },
            "summary": {
                "num_samples": 20,
                "num_successes": 20,
                "num_failures": 0,
            },
            "rows": rows,
        }
        (run_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
        (run_dir / "progress.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "completed_sample_indices": list(range(600, 620)),
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "operator_masks.pt").write_bytes(b"test-mask-artifact")

    def test_completed_seed_validator_enforces_20_rows_and_exact_counts(self):
        manifest = json.loads(json.dumps(self.manifest))
        with tempfile.TemporaryDirectory(
            dir=protocol.ROOT_DIR / "runs"
        ) as directory:
            root = Path(directory)
            self._write_completed_seed(manifest, root, 101)
            rows, hashes = protocol.validate_completed_seed(manifest, 101)
            self.assertEqual(len(rows), 20)
            self.assertEqual([row["sample_index"] for row in rows], list(range(600, 620)))
            self.assertTrue(all(row["operator_evaluations"] == 2000 for row in rows))
            self.assertEqual(set(hashes), {
                "per_sample.csv",
                "report.json",
                "progress.json",
                "operator_masks.pt",
            })

            csv_path = root / "seed_101" / "per_sample.csv"
            with csv_path.open(encoding="utf-8", newline="") as handle:
                broken = list(csv.DictReader(handle))
            broken[0]["denoiser_evaluations"] = "999"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(broken[0]))
                writer.writeheader()
                writer.writerows(broken)
            with self.assertRaisesRegex(ValueError, "denoiser_evaluations"):
                protocol.validate_completed_seed(manifest, 101)

    def test_execute_refuses_nonempty_output_without_starting_subprocess(self):
        manifest = json.loads(json.dumps(self.manifest))
        with tempfile.TemporaryDirectory(
            dir=protocol.ROOT_DIR / "runs"
        ) as directory:
            root = Path(directory)
            manifest["output_root"] = root.as_posix()
            occupied = root / "seed_101"
            occupied.mkdir()
            (occupied / "partial.txt").write_text("do not overwrite", encoding="utf-8")
            args = argparse.Namespace(
                manifest=protocol.DEFAULT_MANIFEST,
                lock=protocol.DEFAULT_LOCK,
                seed=[101],
                python=sys.executable,
                execute=True,
            )
            with mock.patch.object(protocol, "load_manifest", return_value=manifest), mock.patch.object(
                protocol, "require_lock", return_value={}
            ), mock.patch.object(protocol.subprocess, "run") as subprocess_run:
                with self.assertRaises(FileExistsError):
                    protocol.run_action(args)
                subprocess_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
