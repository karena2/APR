from __future__ import annotations

import json
import runpy
import sys
import time
from pathlib import Path
from typing import Any


def parse_args(argv: list[str]) -> tuple[Path, Path, list[str]]:
    if "--" not in argv:
        raise SystemExit("usage: profiled_baseline_runner.py --metrics-path PATH -- SCRIPT [ARGS...]")
    separator = argv.index("--")
    runner_args = argv[:separator]
    script_args = argv[separator + 1 :]
    if len(script_args) < 1:
        raise SystemExit("missing script after --")
    metrics_path: Path | None = None
    index = 0
    while index < len(runner_args):
        item = runner_args[index]
        if item == "--metrics-path" and index + 1 < len(runner_args):
            metrics_path = Path(runner_args[index + 1])
            index += 2
        else:
            raise SystemExit(f"unknown runner argument: {item}")
    if metrics_path is None:
        raise SystemExit("missing --metrics-path")
    return metrics_path, Path(script_args[0]), script_args[1:]


def maybe_prepare_cuda_peak_stats() -> Any | None:
    try:
        import torch
    except Exception:
        return None
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            for device_index in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(device_index)
    except Exception:
        pass
    return torch


def collect_cuda_metrics(torch_module: Any | None) -> dict[str, Any]:
    if torch_module is None:
        return {
            "torch_cuda_available": False,
            "torch_cuda_error": "torch import failed in profiling wrapper",
        }
    try:
        if not torch_module.cuda.is_available():
            return {"torch_cuda_available": False}
        torch_module.cuda.synchronize()
        per_device = []
        total_allocated_mb = 0.0
        total_reserved_mb = 0.0
        for device_index in range(torch_module.cuda.device_count()):
            allocated_mb = float(torch_module.cuda.max_memory_allocated(device_index) / (1024.0**2))
            reserved_mb = float(torch_module.cuda.max_memory_reserved(device_index) / (1024.0**2))
            total_allocated_mb += allocated_mb
            total_reserved_mb += reserved_mb
            per_device.append(
                {
                    "device_index": int(device_index),
                    "device_name": torch_module.cuda.get_device_name(device_index),
                    "max_memory_allocated_mb": allocated_mb,
                    "max_memory_reserved_mb": reserved_mb,
                }
            )
        return {
            "torch_cuda_available": True,
            "torch_cuda_max_memory_allocated_mb": total_allocated_mb,
            "torch_cuda_max_memory_reserved_mb": total_reserved_mb,
            "torch_cuda_peak_memory_devices": per_device,
            "peak_gpu_memory_mb": total_reserved_mb,
            "peak_gpu_memory_metric": "torch_cuda_max_memory_reserved_mb",
        }
    except Exception as exc:
        return {
            "torch_cuda_available": False,
            "torch_cuda_error": repr(exc),
        }


def write_metrics(metrics_path: Path, metrics: dict[str, Any]) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def exit_code_from_system_exit(exc: SystemExit) -> int:
    if exc.code is None:
        return 0
    if isinstance(exc.code, int):
        return int(exc.code)
    return 1


def main() -> None:
    metrics_path, script_path, script_args = parse_args(sys.argv[1:])
    torch_module = maybe_prepare_cuda_peak_stats()
    started = time.perf_counter()
    exit_code = 0
    try:
        sys.argv = [str(script_path), *script_args]
        runpy.run_path(str(script_path), run_name="__main__")
    except SystemExit as exc:
        exit_code = exit_code_from_system_exit(exc)
    finally:
        metrics = collect_cuda_metrics(torch_module)
        metrics["profiled_script"] = str(script_path)
        metrics["profiled_script_args"] = script_args
        metrics["profiled_exit_code"] = int(exit_code)
        metrics["profiled_wall_time_sec"] = float(time.perf_counter() - started)
        write_metrics(metrics_path, metrics)
    if exit_code != 0:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
