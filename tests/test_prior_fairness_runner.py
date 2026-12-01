from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from rebuttal_baselines.run_prior_fairness import (
    DEFAULT_MANIFEST,
    load_json,
    read_validation_result,
    validation_jobs,
)


class PriorFairnessRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_json(DEFAULT_MANIFEST)

    def test_red_jobs_use_isolation_wrapper(self):
        jobs = validation_jobs(
            self.manifest,
            ["red_cdp"],
            Path("runs/test_prior_fairness"),
            "cuda",
        )
        self.assertEqual(len(jobs), 24)
        command = jobs[0]["command"]
        self.assertIn("run_isolated_baseline.py", command[1])
        separator = command.index("--")
        baseline_args = command[separator + 1 :]
        self.assertNotIn("--start-index", baseline_args)
        self.assertNotIn("--max-samples", baseline_args)
        self.assertNotIn("--save-dir", baseline_args)

    def _write_artifacts(
        self,
        save_dir: Path,
        *,
        indices: list[int],
        failures: set[int] | None = None,
    ) -> None:
        failures = failures or set()
        rows = []
        for index in indices:
            failed = index in failures
            rows.append(
                {
                    "sample_index": index,
                    "phase_psnr_db": "" if failed else 20.0 + index / 1000.0,
                    "runtime_sec": "" if failed else 1.0,
                    "failure_type": "SyntheticFailure" if failed else "",
                    "failure_reason": "test" if failed else "",
                }
            )
        save_dir.mkdir(parents=True)
        with (save_dir / "per_sample.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        successful = [row for row in rows if not row["failure_type"]]
        report = {
            "summary": {
                "num_samples": len(rows),
                **(
                    {
                        "phase_psnr_db_mean": sum(
                            float(row["phase_psnr_db"]) for row in successful
                        )
                        / len(successful),
                        "runtime_sec_mean": 1.0,
                    }
                    if successful
                    else {}
                ),
            },
            "rows": rows,
        }
        (save_dir / "report.json").write_text(
            json.dumps(report), encoding="utf-8"
        )

    def test_validation_reader_accepts_complete_bank_and_counts_failures(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            save_dir = Path(temp_dir) / "run"
            self._write_artifacts(
                save_dir,
                indices=[500, 501, 502],
                failures={501},
            )
            result = read_validation_result(
                {
                    "save_dir": save_dir,
                    "start_index": 500,
                    "expected_count": 3,
                }
            )
            self.assertEqual(result["failures"], 1)
            self.assertEqual(result["successful_instances"], 2)

    def test_validation_reader_rejects_duplicate_or_missing_indices(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            save_dir = Path(temp_dir) / "run"
            self._write_artifacts(save_dir, indices=[500, 500, 502])
            with self.assertRaisesRegex(ValueError, "missing, duplicated"):
                read_validation_result(
                    {
                        "save_dir": save_dir,
                        "start_index": 500,
                        "expected_count": 3,
                    }
                )

    def test_validation_reader_rejects_all_failed_candidate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            save_dir = Path(temp_dir) / "run"
            indices = [500, 501, 502]
            self._write_artifacts(
                save_dir,
                indices=indices,
                failures=set(indices),
            )
            with self.assertRaisesRegex(RuntimeError, "all 3 validation samples failed"):
                read_validation_result(
                    {
                        "save_dir": save_dir,
                        "start_index": 500,
                        "expected_count": 3,
                    }
                )


if __name__ == "__main__":
    unittest.main()
