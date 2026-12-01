from __future__ import annotations

import unittest

from baselines.B2A_twf import build_parser as build_b2_parser
from baselines.B4A_robust_tv import build_parser as build_b4_parser
from baselines.B5A_phasemax import build_parser as build_b5_parser
from baselines.B6_difffpr import build_parser as build_b6_parser
from baselines._paired_baseline_common import build_b1_parser, build_b3_parser
from rebuttal_baselines.run_remaining_baselines import (
    DEFAULT_MANIFEST,
    candidates,
    holdout_jobs,
    load_json,
    select_best_candidate,
    validation_jobs,
)


class RemainingBaselineRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_json(DEFAULT_MANIFEST)

    def test_grid_has_preregistered_candidate_and_job_counts(self):
        counts = {
            method["id"]: len(candidates(method))
            for method in self.manifest["classical_methods"]
        }
        self.assertEqual(
            counts,
            {
                "null_pap": 4,
                "twf_inspired": 18,
                "raf_adapted": 4,
                "robust_admm": 8,
                "phasemax_style": 4,
            },
        )
        self.assertEqual(len(validation_jobs(self.manifest)), 114)
        twf_jobs = validation_jobs(self.manifest, {"twf_inspired"})
        self.assertEqual(len(twf_jobs), 54)
        self.assertEqual({job["method"] for job in twf_jobs}, {"twf_inspired"})

    def test_phasemax_grid_never_decouples_duplicate_step_flags(self):
        method = next(
            method
            for method in self.manifest["classical_methods"]
            if method["id"] == "phasemax_style"
        )
        for candidate in candidates(method):
            self.assertEqual(
                candidate["args"]["--step-size"],
                candidate["args"]["--phasemax-step"],
            )

    def test_every_generated_flag_exists_in_target_parser(self):
        parsers = {
            "null_pap": build_b1_parser(),
            "twf_inspired": build_b2_parser(),
            "raf_adapted": build_b3_parser(),
            "robust_admm": build_b4_parser(),
            "phasemax_style": build_b5_parser(),
            "difffpr_prior_off": build_b6_parser(),
            "difffpr_prior_on": build_b6_parser(),
        }
        for method in self.manifest["classical_methods"]:
            valid = parsers[method["id"]]._option_string_actions
            flags = set(method.get("fixed_args", {})).union(method.get("grid", {}))
            self.assertFalse(flags.difference(valid), method["id"])
        for control in self.manifest["frozen_controls"]:
            valid = parsers[control["id"]]._option_string_actions
            self.assertFalse(set(control["args"]).difference(valid), control["id"])
        common_flags = {
            "--data-dir",
            "--split",
            "--image-size",
            "--num-masks",
            "--mask-design",
            "--snr-db",
            "--precision",
            "--device",
            "--seed",
            "--eps",
            "--log-every",
            "--no-save-figures",
        }
        for method_id, parser in parsers.items():
            self.assertFalse(
                common_flags.difference(parser._option_string_actions),
                method_id,
            )

    def test_holdout_plan_has_seven_methods_and_three_seeds(self):
        selection = {
            "winners": {
                method["id"]: {"args": candidates(method)[0]["args"]}
                for method in self.manifest["classical_methods"]
            }
        }
        jobs = holdout_jobs(self.manifest, selection)
        self.assertEqual(len(jobs), 21)
        self.assertEqual({job["seed"] for job in jobs}, {101, 202, 303})
        self.assertEqual(
            {job["method"] for job in jobs},
            {
                "null_pap",
                "twf_inspired",
                "raf_adapted",
                "robust_admm",
                "phasemax_style",
                "difffpr_prior_off",
                "difffpr_prior_on",
            },
        )
        for job in jobs:
            command = job["command"]
            separator = command.index("--")
            baseline_args = command[separator + 1 :]
            self.assertNotIn("--start-index", baseline_args)
            self.assertNotIn("--max-samples", baseline_args)
            self.assertNotIn("--save-dir", baseline_args)

    def test_selection_blocks_when_every_candidate_failed(self):
        records = [
            {
                "candidate_id": "failed_a",
                "failures": 300,
                "successful_instances": 0,
                "phase_psnr_db_mean": None,
                "operator_evaluations_mean": None,
                "runtime_sec_mean": None,
            },
            {
                "candidate_id": "failed_b",
                "failures": 300,
                "successful_instances": 0,
                "phase_psnr_db_mean": None,
                "operator_evaluations_mean": None,
                "runtime_sec_mean": None,
            },
        ]
        with self.assertRaisesRegex(RuntimeError, "selection is blocked"):
            select_best_candidate("synthetic", records)

    def test_selection_prefers_fewer_failures_before_psnr(self):
        records = [
            {
                "candidate_id": "high_psnr_with_failure",
                "failures": 1,
                "successful_instances": 299,
                "phase_psnr_db_mean": 40.0,
                "operator_evaluations_mean": 100.0,
                "runtime_sec_mean": 1.0,
            },
            {
                "candidate_id": "complete",
                "failures": 0,
                "successful_instances": 300,
                "phase_psnr_db_mean": 30.0,
                "operator_evaluations_mean": 100.0,
                "runtime_sec_mean": 1.0,
            },
        ]
        winner = select_best_candidate("synthetic", records)
        self.assertEqual(winner["candidate_id"], "complete")


if __name__ == "__main__":
    unittest.main()
