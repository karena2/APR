from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from rebuttal_baselines.audit_unrolled_retraining import (
    LOCK_PATH,
    METHODS,
    TRAINING_ROOT,
    audit_job,
    holdout_command,
    verify_acceptance_lock,
)


def fake_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class UnrolledRetrainingAuditTests(unittest.TestCase):
    def make_valid_job(self, root: Path, method_index: int = 0, seed: int = 101):
        spec = METHODS[method_index]
        job_dir = root / TRAINING_ROOT / spec.directory / f"seed_{seed}"
        job_dir.mkdir(parents=True)
        checkpoint = job_dir / "checkpoint.pt"
        checkpoint.write_bytes(b"synthetic checkpoint bytes")
        checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

        history = []
        for epoch in range(1, 11):
            history.append(
                {
                    "epoch": float(epoch),
                    "selection_phase_psnr_db": float(epoch),
                    "selected_checkpoint": 1.0 if epoch == 10 else 0.0,
                }
            )
        argv = [
            spec.script,
            "--num-masks",
            "1",
            "--seed",
            str(seed),
            "--num-layers",
            "12",
            "--train-epochs",
            "10",
            "--selection-start-index",
            "500",
            "--selection-max-samples",
            "25",
            "--holdout-start-index",
            "600",
            "--holdout-max-samples",
            "50",
        ]
        required_sources = [
            spec.script,
            "baselines/unrolled_common.py",
            "config/schema.py",
            "core/operator_cdp.py",
            "utils/baseline_instrumentation.py",
        ]
        metadata = {
            "format_version": 2,
            "history": history,
            "config": {
                "init": "truncated_spectral",
                "image_size": 256,
                "num_masks": 1,
                "mask_type": "uniform_phase",
                "solver": spec.solver,
                "prior": "small",
                "max_iters": 12,
                "seed": seed,
                "snr_db": 30.0,
                "precision": 32,
            },
            "architecture": {
                "num_layers": 12,
                "hidden_channels": 32,
                "unrolled_denoiser": "small",
                "init": "truncated_spectral",
            },
            "protocol": {
                "training": {
                    "split": "train",
                    "start_index": 0,
                    "max_samples": 5000,
                    "effective_samples": 5000,
                    "bank_sha256": fake_sha("train"),
                    "first_path": "train/first.png",
                    "last_path": "train/last.png",
                },
                "selection": {
                    "split": "validation",
                    "start_index": 500,
                    "max_samples": 25,
                    "effective_samples": 25,
                    "bank_sha256": fake_sha("selection"),
                    "first_path": "validation/500.png",
                    "last_path": "validation/524.png",
                    "metric": "phase_psnr_db",
                    "selected_epochs": [10],
                },
                "untouched_holdout": {
                    "split": "validation",
                    "start_index": 600,
                    "max_samples": 50,
                    "accessed_during_training": False,
                },
            },
            "reproducibility": {
                "argv": argv,
                "command": " ".join(argv),
                "environment": {
                    "git_commit": "a" * 40,
                    "git_dirty": False,
                },
                "source_sha256": {
                    path: fake_sha(path) for path in required_sources
                },
            },
        }
        manifest = {
            "checkpoint_path": checkpoint.relative_to(root).as_posix(),
            "checkpoint_sha256": checkpoint_sha,
            "metadata": metadata,
        }
        (job_dir / "checkpoint.pt.manifest.json").write_text(
            json.dumps(manifest),
            encoding="utf-8",
        )
        report = {
            "dataset": {
                "split": "validation",
                "num_selected_images": 25,
            },
            "mask_shape": [1, 256, 256],
            "summary": {"num_failures": 0},
            "rows": [{"sample_index": index} for index in range(500, 525)],
        }
        (job_dir / "report.json").write_text(
            json.dumps(report),
            encoding="utf-8",
        )
        with (job_dir / "per_sample.csv").open(
            "w",
            encoding="utf-8",
            newline="",
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample_index"])
            writer.writeheader()
            for index in range(500, 525):
                writer.writerow({"sample_index": index})
        (job_dir / "operator_masks.pt").write_bytes(b"synthetic mask artifact")
        return spec, checkpoint

    def test_valid_job_is_accepted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            spec, _ = self.make_valid_job(root)
            result = audit_job(root, spec, 101)
            self.assertTrue(result["accepted"], result["errors"])

    def test_checkpoint_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            spec, checkpoint = self.make_valid_job(root)
            checkpoint.write_bytes(b"tampered")
            result = audit_job(root, spec, 101)
            self.assertFalse(result["accepted"])
            self.assertTrue(
                any("checkpoint SHA-256" in error for error in result["errors"])
            )

    def test_holdout_command_is_eval_only_and_isolated(self):
        command = holdout_command(METHODS[1], 202)
        self.assertIn("rebuttal_baselines/run_isolated_baseline.py", command)
        self.assertIn("--eval-only", command)
        self.assertEqual(command[command.index("--start-index") + 1], "600")
        self.assertEqual(command[command.index("--max-samples") + 1], "50")
        self.assertIn("seed_202/checkpoint.pt", " ".join(command))

    def test_acceptance_lock_detects_checkpoint_replacement(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            audit = {
                "jobs": [
                    {
                        "method": "B8A",
                        "seed": 101,
                        "checkpoint_sha256": "a" * 64,
                    }
                ]
            }
            lock_path = root / LOCK_PATH
            lock_path.parent.mkdir(parents=True)
            lock_path.write_text(
                json.dumps(
                    {
                        "accepted": True,
                        "checkpoint_sha256": {"B8A/seed_101": "b" * 64},
                    }
                ),
                encoding="utf-8",
            )
            errors = verify_acceptance_lock(root, audit)
            self.assertTrue(any("differ" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
