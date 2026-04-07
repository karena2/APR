from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase_retrieval.benchmark import ReviewBenchmarkConfig, resolve_device, run_review_benchmark
from phase_retrieval.methods import METHODS


@dataclass
class SuiteAggregateRecord:
    method: str
    problems: int
    mean_final_objective: float
    mean_best_objective: float
    mean_final_rel_signal_error: float
    mean_best_rel_signal_error: float
    mean_final_mse: float
    mean_final_mae: float
    mean_final_psnr_db: float
    mean_final_ssim: float


def default_methods_for_operator(operator_type: str) -> list[str]:
    methods = sorted(METHODS.keys())
    if operator_type.lower() in {"coded-diffraction", "coded_diffraction", "cdi"}:
        methods = [method for method in methods if method != "prime"]
    return methods


def _mean(values: List[float]) -> float:
    return sum(values) / max(len(values), 1)


def _finite_or_inf(value: float) -> float:
    return value if math.isfinite(value) else float("inf")


def _preset_defaults(name: str) -> Dict[str, object]:
    normalized = name.lower()
    if normalized == "coded-diffraction-images":
        return {
            "sample_type": "image",
            "sample_names": ["camera", "coins", "moon", "astronaut"],
            "operator_type": "coded-diffraction",
            "image_size": 32,
            "n_masks": 6,
            "oversampling_ratio": 6.0,
            "methods": default_methods_for_operator("coded-diffraction"),
        }
    if normalized == "gaussian-classic":
        return {
            "sample_type": "random",
            "random_instances": 4,
            "operator_type": "gaussian",
            "signal_dim": 64,
            "oversampling_ratio": 6.0,
            "methods": sorted(METHODS.keys()),
        }
    raise ValueError(f"Unknown suite preset: {name}")


def _load_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _aggregate_summary_rows(rows_per_problem: List[List[Dict[str, str]]]) -> List[SuiteAggregateRecord]:
    by_method: Dict[str, List[Dict[str, str]]] = {}
    for rows in rows_per_problem:
        for row in rows:
            by_method.setdefault(row["method"], []).append(row)

    aggregate_rows: List[SuiteAggregateRecord] = []
    for method, rows in by_method.items():
        aggregate_rows.append(
            SuiteAggregateRecord(
                method=method,
                problems=len(rows),
                mean_final_objective=_mean([_finite_or_inf(float(row["final_objective"])) for row in rows]),
                mean_best_objective=_mean([_finite_or_inf(float(row["best_objective"])) for row in rows]),
                mean_final_rel_signal_error=_mean([_finite_or_inf(float(row["final_rel_signal_error"])) for row in rows]),
                mean_best_rel_signal_error=_mean([_finite_or_inf(float(row["best_rel_signal_error"])) for row in rows]),
                mean_final_mse=_mean([_finite_or_inf(float(row["final_mse"])) for row in rows]),
                mean_final_mae=_mean([_finite_or_inf(float(row["final_mae"])) for row in rows]),
                mean_final_psnr_db=_mean([_finite_or_inf(float(row["final_psnr_db"])) for row in rows]),
                mean_final_ssim=_mean([_finite_or_inf(float(row["final_ssim"])) for row in rows]),
            )
        )
    aggregate_rows.sort(key=lambda item: (-_finite_or_inf(item.mean_final_psnr_db), _finite_or_inf(item.mean_final_rel_signal_error)))
    return aggregate_rows


def _aggregate_full_test_rows(rows_per_problem: List[List[Dict[str, str]]]) -> List[SuiteAggregateRecord]:
    by_method: Dict[str, List[Dict[str, str]]] = {}
    for rows in rows_per_problem:
        for row in rows:
            by_method.setdefault(row["method"], []).append(row)

    aggregate_rows: List[SuiteAggregateRecord] = []
    for method, rows in by_method.items():
        aggregate_rows.append(
            SuiteAggregateRecord(
                method=method,
                problems=len(rows),
                mean_final_objective=_mean([_finite_or_inf(float(row["mean_final_objective"])) for row in rows]),
                mean_best_objective=_mean([_finite_or_inf(float(row["mean_best_objective"])) for row in rows]),
                mean_final_rel_signal_error=_mean([_finite_or_inf(float(row["mean_final_rel_signal_error"])) for row in rows]),
                mean_best_rel_signal_error=_mean([_finite_or_inf(float(row["mean_best_rel_signal_error"])) for row in rows]),
                mean_final_mse=_mean([_finite_or_inf(float(row["mean_final_mse"])) for row in rows]),
                mean_final_mae=_mean([_finite_or_inf(float(row["mean_final_mae"])) for row in rows]),
                mean_final_psnr_db=_mean([_finite_or_inf(float(row["mean_final_psnr_db"])) for row in rows]),
                mean_final_ssim=_mean([_finite_or_inf(float(row["mean_final_ssim"])) for row in rows]),
            )
        )
    aggregate_rows.sort(key=lambda item: (-_finite_or_inf(item.mean_final_psnr_db), _finite_or_inf(item.mean_final_rel_signal_error)))
    return aggregate_rows


def _write_aggregate_csv(rows: List[SuiteAggregateRecord], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SuiteAggregateRecord.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def _write_suite_report(
    *,
    suite_name: str,
    output_dir: Path,
    problem_names: List[str],
    summary_rows: List[SuiteAggregateRecord],
    full_test_rows: List[SuiteAggregateRecord],
    cfg: argparse.Namespace,
) -> None:
    lines = [
        "# Review Suite",
        "",
        f"- Suite: `{suite_name}`",
        f"- Problems: `{len(problem_names)}`",
        f"- Problem labels: `{', '.join(problem_names)}`",
        f"- Device: `{resolve_device(cfg.device)}`",
        f"- Operator: `{cfg.operator_type}`",
        f"- Sample type: `{cfg.sample_type}`",
        f"- SNR: `{'inf' if math.isinf(float(cfg.snr_db)) else f'{cfg.snr_db:.2f} dB'}`",
        f"- Tune trials: `{cfg.tune_trials}`",
        f"- Full-test trials: `{cfg.full_test_trials}`",
        "",
        "## Aggregated Summary",
        "",
        "| Rank | Method | Problems | Mean Final Rel. Error | Mean Best Rel. Error | Mean PSNR (dB) | Mean SSIM |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(summary_rows, start=1):
        lines.append(
            f"| {rank} | {row.method} | {row.problems} | {row.mean_final_rel_signal_error:.6f} | "
            f"{row.mean_best_rel_signal_error:.6f} | {row.mean_final_psnr_db:.4f} | {row.mean_final_ssim:.6f} |"
        )
    if full_test_rows:
        lines.extend(
            [
                "",
                "## Aggregated Full Test",
                "",
                "| Rank | Method | Problems | Mean Final Rel. Error | Mean Best Rel. Error | Mean PSNR (dB) | Mean SSIM |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for rank, row in enumerate(full_test_rows, start=1):
            lines.append(
                f"| {rank} | {row.method} | {row.problems} | {row.mean_final_rel_signal_error:.6f} | "
                f"{row.mean_best_rel_signal_error:.6f} | {row.mean_final_psnr_db:.4f} | {row.mean_final_ssim:.6f} |"
            )
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a multi-problem phase-retrieval review suite.")
    parser.add_argument("--suite", type=str, default=None, choices=["coded-diffraction-images", "gaussian-classic"])
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--signal-dim", type=int, default=64)
    parser.add_argument("--oversampling-ratio", type=float, default=6.0)
    parser.add_argument("--tune-trials", type=int, default=1)
    parser.add_argument("--full-test-trials", type=int, default=2)
    parser.add_argument("--max-iters", type=int, default=120)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="complex64", choices=["complex64", "complex128"])
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--save-visuals", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--sample-type", type=str, default="image", choices=["random", "image"])
    parser.add_argument("--sample-name", type=str, default="camera")
    parser.add_argument("--sample-names", nargs="+", default=None)
    parser.add_argument("--sample-path", type=str, default=None)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--phase-mode", type=str, default="zero", choices=["zero", "random"])
    parser.add_argument("--operator-type", type=str, default="coded-diffraction", choices=["gaussian", "coded-diffraction"])
    parser.add_argument("--n-masks", type=int, default=None)
    parser.add_argument("--snr-db", type=float, default=float("inf"))
    parser.add_argument("--random-instances", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default="results/review_suite")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    if args.suite is not None:
        preset = _preset_defaults(args.suite)
        for key, value in preset.items():
            if key == "methods" and args.methods is None:
                args.methods = value
            elif key == "sample_names" and args.sample_names is None:
                args.sample_names = value
            elif getattr(args, key, None) == build_argparser().get_default(key):
                setattr(args, key, value)

    dtype = torch.complex64 if args.dtype == "complex64" else torch.complex128
    methods = args.methods or default_methods_for_operator(args.operator_type)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    problem_names: List[str] = []
    summary_per_problem: List[List[Dict[str, str]]] = []
    full_test_per_problem: List[List[Dict[str, str]]] = []

    if args.sample_type == "image":
        sample_names = args.sample_names or [args.sample_name]
        for problem_index, sample_name in enumerate(sample_names):
            problem_name = sample_name
            problem_names.append(problem_name)
            run_output_dir = runs_dir / problem_name
            print(f"Running image problem: {problem_name}")
            run_cfg = ReviewBenchmarkConfig(
                methods=methods,
                signal_dim=args.signal_dim,
                oversampling_ratio=args.oversampling_ratio,
                tune_trials=args.tune_trials,
                full_test_trials=args.full_test_trials,
                max_iters=args.max_iters,
                dtype=dtype,
                device=args.device,
                base_seed=args.base_seed + 10_000 * problem_index,
                comparison_seed=args.base_seed + 500_000 + 10_000 * problem_index,
                save_visuals=args.save_visuals,
                sample_type="image",
                sample_name=sample_name,
                sample_path=args.sample_path,
                image_size=args.image_size,
                phase_mode=args.phase_mode,
                operator_type=args.operator_type,
                n_masks=args.n_masks,
                snr_db=args.snr_db,
                output_dir=str(run_output_dir),
            )
            run_review_benchmark(run_cfg)
            summary_per_problem.append(_load_csv_rows(run_output_dir / "summary.csv"))
            if args.full_test_trials > 0:
                full_test_per_problem.append(_load_csv_rows(run_output_dir / "full_test_summary.csv"))
    else:
        for problem_index in range(args.random_instances):
            problem_name = f"random_{problem_index:03d}"
            problem_names.append(problem_name)
            run_output_dir = runs_dir / problem_name
            print(f"Running random problem: {problem_name}")
            run_cfg = ReviewBenchmarkConfig(
                methods=methods,
                signal_dim=args.signal_dim,
                oversampling_ratio=args.oversampling_ratio,
                tune_trials=args.tune_trials,
                full_test_trials=args.full_test_trials,
                max_iters=args.max_iters,
                dtype=dtype,
                device=args.device,
                base_seed=args.base_seed + 10_000 * problem_index,
                comparison_seed=args.base_seed + 500_000 + 10_000 * problem_index,
                save_visuals=args.save_visuals,
                sample_type="random",
                sample_name=args.sample_name,
                sample_path=args.sample_path,
                image_size=args.image_size,
                phase_mode=args.phase_mode,
                operator_type=args.operator_type,
                n_masks=args.n_masks,
                snr_db=args.snr_db,
                output_dir=str(run_output_dir),
            )
            run_review_benchmark(run_cfg)
            summary_per_problem.append(_load_csv_rows(run_output_dir / "summary.csv"))
            if args.full_test_trials > 0:
                full_test_per_problem.append(_load_csv_rows(run_output_dir / "full_test_summary.csv"))

    suite_summary_rows = _aggregate_summary_rows(summary_per_problem)
    _write_aggregate_csv(suite_summary_rows, output_dir / "suite_summary.csv")

    suite_full_test_rows: List[SuiteAggregateRecord] = []
    if full_test_per_problem:
        suite_full_test_rows = _aggregate_full_test_rows(full_test_per_problem)
        _write_aggregate_csv(suite_full_test_rows, output_dir / "suite_full_test_summary.csv")

    _write_suite_report(
        suite_name=args.suite or "custom",
        output_dir=output_dir,
        problem_names=problem_names,
        summary_rows=suite_summary_rows,
        full_test_rows=suite_full_test_rows,
        cfg=args,
    )
    (output_dir / "suite_config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "methods": methods,
                "dtype": str(dtype),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Resolved device: {resolve_device(args.device)}")
    print(f"Suite output: {output_dir}")
    print(f"Aggregated summary: {output_dir / 'suite_summary.csv'}")
    if suite_full_test_rows:
        print(f"Aggregated full-test summary: {output_dir / 'suite_full_test_summary.csv'}")
    if suite_summary_rows:
        best = suite_summary_rows[0]
        print(
            f"Top suite method: {best.method} | "
            f"mean_final_rel_signal_error={best.mean_final_rel_signal_error:.4f} | "
            f"mean_psnr_db={best.mean_final_psnr_db:.2f} | "
            f"mean_ssim={best.mean_final_ssim:.4f}"
        )


if __name__ == "__main__":
    main()
