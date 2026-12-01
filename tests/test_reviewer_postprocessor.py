from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from rebuttal_baselines.postprocess_reviewer_tables import (
    cluster_bootstrap_mean_ci,
    interpolate_trajectory,
    load_method,
    paired_delta,
)


class ReviewerPostprocessorTests(unittest.TestCase):
    def test_cluster_bootstrap_is_deterministic_and_cluster_weighted(self):
        clusters = {
            600: [1.0, 2.0, 3.0],
            601: [4.0, 5.0, 6.0],
        }
        first = cluster_bootstrap_mean_ci(clusters, replicates=200, seed=17)
        second = cluster_bootstrap_mean_ci(clusters, replicates=200, seed=17)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first["mean"], 3.5)
        self.assertEqual(first["num_image_clusters"], 2)

    def test_trajectory_interpolation_never_extrapolates(self):
        points = [
            {"runtime_sec": 1.0, "phase_psnr_db": 20.0},
            {"runtime_sec": 3.0, "phase_psnr_db": 24.0},
        ]
        self.assertAlmostEqual(
            interpolate_trajectory(points, x_field="runtime_sec", target=2.0),
            22.0,
        )
        self.assertIsNone(
            interpolate_trajectory(points, x_field="runtime_sec", target=0.5)
        )
        self.assertIsNone(
            interpolate_trajectory(points, x_field="runtime_sec", target=4.0)
        )

    def test_paired_delta_requires_complete_seed_clusters(self):
        protocol = {
            "seeds": [101, 202, 303],
            "start_index": 600,
            "num_samples_per_seed": 2,
            "bootstrap_replicates": 100,
            "bootstrap_seed": 7,
        }
        off_rows = {}
        on_rows = {}
        for seed in protocol["seeds"]:
            for index in (600, 601):
                key = (seed, index)
                off_rows[key] = {
                    "success": True,
                    "phase_psnr_db": 20.0,
                    "image_path": f"{index}.png",
                }
                on_rows[key] = {
                    "success": True,
                    "phase_psnr_db": 22.0,
                    "image_path": f"{index}.png",
                }
        result = paired_delta(
            {"rows": off_rows},
            {"rows": on_rows},
            protocol,
        )
        self.assertTrue(result["complete"], result["errors"])
        self.assertAlmostEqual(result["delta_psnr_db"]["mean"], 2.0)
        self.assertEqual(result["complete_image_clusters"], 2)

        on_rows[(303, 601)]["success"] = False
        incomplete = paired_delta(
            {"rows": off_rows},
            {"rows": on_rows},
            protocol,
        )
        self.assertTrue(incomplete["complete"])
        self.assertFalse(incomplete["all_image_clusters_complete"])
        self.assertEqual(incomplete["complete_image_clusters"], 1)

    def test_method_loader_validates_all_seed_image_rows(self):
        protocol = {
            "seeds": [101, 202, 303],
            "start_index": 600,
            "num_samples_per_seed": 2,
            "bootstrap_replicates": 100,
            "bootstrap_seed": 11,
        }
        spec = {
            "id": "synthetic",
            "name": "Synthetic",
            "fidelity": "Test",
            "r3": True,
            "path_template": "runs/synthetic/seed_{seed}",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for seed in protocol["seeds"]:
                run_dir = root / "runs" / "synthetic" / f"seed_{seed}"
                run_dir.mkdir(parents=True)
                rows = []
                for index in (600, 601):
                    rows.append(
                        {
                            "sample_index": index,
                            "image_path": f"validation/{index}.png",
                            "phase_psnr_db": 20.0 + seed / 1000.0,
                            "measurement_residual": 0.1,
                            "runtime_sec": 1.0,
                            "iterations": 12,
                            "operator_evaluations": 24,
                            "prior_calls": 12,
                            "peak_memory_mb": 100,
                            "failure_type": "",
                            "failure_reason": "",
                        }
                    )
                with (run_dir / "per_sample.csv").open(
                    "w",
                    encoding="utf-8",
                    newline="",
                ) as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                report = {
                    "rows": rows,
                    "logs": [
                        {
                            "sample_index": row["sample_index"],
                            "logs": [
                                {
                                    "runtime_sec": 1.0,
                                    "operator_evaluations": 24,
                                    "phase_psnr_db": row["phase_psnr_db"],
                                }
                            ],
                        }
                        for row in rows
                    ],
                }
                (run_dir / "report.json").write_text(
                    json.dumps(report),
                    encoding="utf-8",
                )
            method = load_method(root, spec, protocol)
            self.assertTrue(method["complete"], method["errors"])
            self.assertEqual(method["num_observed"], 6)
            self.assertEqual(method["num_failures"], 0)
            self.assertEqual(method["summary"]["phase_psnr_db"]["n"], 6)


if __name__ == "__main__":
    unittest.main()
