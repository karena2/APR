from __future__ import annotations

import time
import math
import platform
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from statistics import mean, pstdev
from typing import Iterator

import torch

from core.operator_cdp import CDPOperator

ROOT_DIR = Path(__file__).resolve().parents[1]


INSTRUMENTATION_ROW_FIELDS = [
    "forward_calls",
    "adjoint_calls",
    "operator_evaluations",
    "prior_calls",
    "peak_memory_mb",
    "failure_type",
    "failure_reason",
    "instrumentation_batch_size",
    "batch_runtime_sec",
]


def normalize_failure(exc: BaseException) -> dict[str, str]:
    """Convert an exception into stable, serialization-safe failure fields."""
    reason = " ".join(str(exc).split())
    return {
        "failure_type": type(exc).__name__,
        "failure_reason": reason or type(exc).__name__,
    }


def runtime_environment(device: torch.device) -> dict[str, object]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT_DIR,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = "unknown"
    try:
        git_dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=ROOT_DIR,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.SubprocessError):
        git_dirty = None
    device = torch.device(device)
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda" and torch.cuda.is_available()
            else "cpu"
        ),
        "git_commit": commit,
        "git_dirty": git_dirty,
    }


class BaselineRunTracker:
    """Measure only initialization and reconstruction work for one run.

    Dataset loading, observation synthesis, metrics, serialization, and figures
    are outside the timed/counted region. A batched A or A^H invocation counts
    as one operator call; runners must additionally record their batch size.
    """

    def __init__(self, operator: CDPOperator, device: torch.device):
        self.operator = operator
        self.device = torch.device(device)
        self._started_at: float | None = None
        self._paused_seconds = 0.0
        self._algorithm_peak_bytes = 0

    @property
    def uses_cuda(self) -> bool:
        return self.device.type == "cuda" and torch.cuda.is_available()

    def _synchronize(self) -> None:
        if self.uses_cuda:
            torch.cuda.synchronize(self.device)

    def _capture_peak(self) -> None:
        if self.uses_cuda:
            self._algorithm_peak_bytes = max(
                self._algorithm_peak_bytes,
                int(torch.cuda.max_memory_allocated(self.device)),
            )

    def start(self) -> None:
        self.operator.reset_counters()
        self._paused_seconds = 0.0
        self._algorithm_peak_bytes = 0
        self._synchronize()
        if self.uses_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        self._started_at = time.perf_counter()

    def snapshot(self, *, prior_calls: int = 0) -> dict[str, int | float | None]:
        if self._started_at is None:
            raise RuntimeError("BaselineRunTracker.start() must be called first.")
        self._synchronize()
        self._capture_peak()
        elapsed = time.perf_counter() - self._started_at - self._paused_seconds
        return {
            **self.operator.snapshot_counters(),
            "prior_calls": int(prior_calls),
            "runtime_sec": float(max(0.0, elapsed)),
            "peak_memory_mb": (
                float(self._algorithm_peak_bytes / (1024.0**2))
                if self.uses_cuda
                else None
            ),
        }

    @contextmanager
    def pause_diagnostics(self) -> Iterator[None]:
        """Exclude metric/figure work from time, A/A^H counts, and CUDA peak."""
        if self._started_at is None:
            raise RuntimeError("BaselineRunTracker.start() must be called first.")
        self._synchronize()
        self._capture_peak()
        paused_at = time.perf_counter()
        with self.operator.suspend_counting():
            try:
                yield
            finally:
                self._synchronize()
                self._paused_seconds += time.perf_counter() - paused_at
                if self.uses_cuda:
                    # Discard diagnostic allocations while retaining their
                    # pre-pause algorithmic maximum in _algorithm_peak_bytes.
                    torch.cuda.reset_peak_memory_stats(self.device)


def successful_run_fields(
    tracker: BaselineRunTracker,
    *,
    prior_calls: int = 0,
) -> dict[str, int | float | str | None]:
    snapshot = tracker.snapshot(prior_calls=prior_calls)
    return {
        **snapshot,
        "failure_type": "",
        "failure_reason": "",
        "instrumentation_batch_size": 1,
        "batch_runtime_sec": snapshot["runtime_sec"],
    }


def summarize_instrumentation(rows: list[dict[str, object]]) -> dict[str, int | float]:
    for row in rows:
        if str(row.get("failure_type", "")).strip():
            continue
        nonfinite = []
        for name in (
            "phase_psnr_db",
            "measurement_residual",
            "rel_error_phase_aligned",
        ):
            value = row.get(name)
            if value not in (None, "") and not math.isfinite(float(value)):
                nonfinite.append(name)
        if nonfinite:
            row["failure_type"] = "NonFiniteResult"
            row["failure_reason"] = (
                "Non-finite endpoint fields: " + ", ".join(nonfinite)
            )
    failures = [row for row in rows if str(row.get("failure_type", "")).strip()]
    successes = [row for row in rows if not str(row.get("failure_type", "")).strip()]
    summary: dict[str, int | float] = {
        "num_successes": len(successes),
        "num_failures": len(failures),
        "failure_rate": float(len(failures) / len(rows)) if rows else 0.0,
    }
    for name in (
        "forward_calls",
        "adjoint_calls",
        "operator_evaluations",
        "prior_calls",
        "peak_memory_mb",
    ):
        values = [
            float(row[name])
            for row in successes
            if row.get(name) is not None
        ]
        if values:
            summary[f"{name}_mean"] = float(mean(values))
            summary[f"{name}_std"] = (
                float(pstdev(values)) if len(values) > 1 else 0.0
            )
    return summary
