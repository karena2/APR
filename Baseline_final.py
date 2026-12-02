from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines.common import branch_aligned_phase_display  # noqa: E402
from utils.metrics import align_to_ground_truth  # noqa: E402


METHODS = [
    #("B0", "Truncated spectral", "baselines/B0_truncated_spectral.py"),
    ("B1A", "Null init + PAP", "baselines/B1A_null_ap.py"),
    ("B1B", "Bregman init + PAP", "baselines/B1B_bregman_ap.py"),
    ("B2A", "Spectral init + TWF", "baselines/B2A_twf.py"),
    ("B2B", "Bregman init + TWF", "baselines/B2B_bregman_twf.py"),
    ("B3A", "Spectral init + RAF", "baselines/B3A_spectral_raf.py"),
    ("B3B", "Bregman init + RAF", "baselines/B3B_bregman_raf.py"),
    ("B4A", "Robust ADMM", "baselines/B4A_robust_tv.py"),
    ("B4B", "Bregman init + robust ADMM", "baselines/B4B_bregman_robust_tv.py"),
    ("B5A", "PhaseMax", "baselines/B5A_phasemax.py"),
    ("B5B", "Bregman init + PhaseMax", "baselines/B5B_bregman_phasemax.py"),
    ("B6", "DiffFPR", "baselines/B6_difffpr.py"),
    ("B7A", "Online RED", "baselines/B7A_on_red.py"),
    ("B7B", "Bregman init + Online RED", "baselines/B7B_bregman_on_red.py"),
    ("B8A", "Unrolled RAF", "baselines/B8A_unrolled_raf.py"),
    ("B8B", "Bregman init + unrolled RAF", "baselines/B8B_bregman_unrolled_raf.py"),
    ("B9A", "Unrolled fixed-mask PR", "baselines/B9A_unrolled_mask_pr.py"),
    ("B9B", "Bregman init + unrolled fixed-mask PR", "baselines/B9B_bregman_unrolled_mask_pr.py"),
    ("B10A", "HIONet-style AP", "baselines/B10A_hionet_ap.py"),
    ("B10B", "Bregman init + HIONet-style AP", "baselines/B10B_bregman_hionet_ap.py"),
    ("B11A", "TFPnP proximal", "baselines/B11A_tfpnp.py"),
    #("B11B", "Bregman init + TFPnP proximal", "baselines/B11B_bregman_tfpnp.py"),
    ("B12", "Agentic selector", "baselines/B12_agentic_selector.py"),
    ("B12B", "Bregman init + agentic selector", "baselines/B12_agentic_selector.py"),
   # ("B13", "Agentic unrolled", "baselines/B13_agentic_unrolled.py"),
]



LEARNED_BASELINE_CHECKPOINTS = {
    "B8A": ("B8A_unrolled_raf", "checkpoint.pt"),
    "B8B": ("B8B_bregman_unrolled_raf", "checkpoint.pt"),
    "B9A": ("B9A_fixed_mask_unrolled_pr", "checkpoint.pt"),
    "B9B": ("B9B_bregman_fixed_mask_unrolled_pr", "checkpoint.pt"),
    "B10A": ("B10A_hionet_ap", "checkpoint.pt"),
    "B10B": ("B10B_bregman_hionet_ap", "checkpoint.pt"),
    "B11A": ("B11A_tfpnp", "checkpoint.pt"),
    "B11B": ("B11B_bregman_tfpnp", "checkpoint.pt"),
    "B12": ("B12_agentic_selector", "controller.pt"),
    "B12B": ("B12_agentic_selector", "controller.pt"),
    "B13": ("B13_agentic_unrolled", "checkpoint.pt"),
}


RETRAINABLE_LEARNED_BASELINES = {
    "B8A",
    "B8B",
    "B9A",
    "B9B",
    "B10A",
    "B10B",
    "B12",
    "B12B",
    "B13",
}


TRAIN_BATCH_SIZE_METHODS = {
    "B8A",
    "B8B",
    "B9A",
    "B9B",
    "B10A",
    "B10B",
    "B12",
    "B12B",
    "B13",
}


MAX_ITER_METHODS = {
    "B1A",
    "B1B",
    "B2A",
    "B2B",
    "B3A",
    "B3B",
    "B4A",
    "B4B",
    "B5A",
    "B5B",
    "B6",
    "B7A",
    "B7B",
}


LOG_EVERY_METHODS = MAX_ITER_METHODS


EVAL_BATCH_SIZE_METHODS = {
    "B8A",
    "B8B",
    "B9A",
    "B9B",
    "B10A",
    "B10B",
    "B12",
    "B12B",
    "B13",
}


B11_POLICY_METHODS = {"B11A", "B11B"}
B11_DEFAULT_ACTION_PACK = 5


LEGACY_UNROLLED_CHECKPOINT_DIRS = {"B8A": "B8", "B10A": "B10"}


PARAMETER_KEYS = [
    "num_masks",
    "mask_type",
    "snr_db",
    "max_iters",
    "step_size",
    "amplitude_flow_gamma",
    "raar_beta",
    "admm_rho",
    "phasemax_step",
    "prior_strength",
    "prior_every",
    "online_batch_frac",
    "init",
    "init_power_iters",
    "init_project",
    "init_null_frac",
    "init_truncated_spectral_alpha",
    "init_truncated_kernel_size",
    "init_truncated_sigma",
    "init_bregman_divergence",
    "init_bregman_tail",
    "init_bregman_keep_frac",
    "batch_size",
    "policy_variant",
    "max_episode_steps",
    "action_pack",
    "denoiser",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser( description="Run the organized B baselines and create a final comparison table/image.")
    parser.add_argument("--data-dir", type=str, default="data/ffhq256", help="Path to the dataset directory containing train/ and validation/ splits with .npy files. Default: data/ffhq256",)
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "all"])
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/Baseline_final")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default=1)
    parser.add_argument("--mask-design", type=str, default="uniform_phase", choices=["gaussian", "uniform_phase", "binary_j"])
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--plot-sample-offset", type=int, default=0)
    parser.add_argument("--methods", type=str, default="all", help="Comma-separated method ids to run, for example B0,B1A,B2A. Default: all.",)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--auto-download-pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-unrolling", "--train_unrolling", dest="train_unrolling", action=argparse.BooleanOptionalAction, default=False,
        help=("Retrain checkpointed learned/unrolled methods with the current total-run parameters "
            "instead of loading saved checkpoints. Use this after changing --num-masks or --mask-design."),    )
    parser.add_argument("--use-cached-learned-checkpoints",action=argparse.BooleanOptionalAction,default=True,
        help=("When --no-train-unrolling is active, load existing checkpoints and run checkpointed, methods eval-only when available."),)
    parser.add_argument("--learned-checkpoint-root",type=str,default="runs/baselines",help="Root containing learned baseline checkpoint folders, e.g. runs/baselines/B8A_unrolled_raf/checkpoint.pt.",)
    parser.add_argument("--agent-checkpoint",type=str,default="runs/baselines/B12_agentic_selector/controller.pt",help="Optional B12 controller checkpoint used when cached learned checkpoints are enabled.",)
    parser.add_argument("--stochastic-agent-eval-actions", default = True, action="store_true", help="When running B12, sample actions during evaluation instead of taking deterministic argmax actions.",)
    parser.add_argument("--max-iters", type=int, default=600, help="Reconstruction step budget for traditional iterative baselines.")
    parser.add_argument("--agent-max-iters", type=int, default=600, help="Reconstruction step budget for B11 TFPnP and B12 agentic selector.",)
    parser.add_argument("--train-batch-size", type=int, default=None, help="Optional training batch size for learned/unrolled baselines and B12.",)
    parser.add_argument("--train-epochs", type=int, default=None, help="Optional training epochs for learned/unrolled baselines, B12, and B13.",)
    parser.add_argument("--extra-train-epochs", type=int, default=None, help="Optional extra epochs when resuming B13 from an existing checkpoint.",)
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional max train samples for learned/unrolled baselines, B12, and B13.",)
    parser.add_argument("--eval-batch-size", type=int, default=500, help="Optional evaluation batch size for baselines that support batched reconstruction.")
    parser.add_argument("--unrolled-num-layers", type=int, default=None, help="Optional num_layers for learned unrolled baselines and B13.",)
    parser.add_argument("--parallel-methods", type=int, default=1, help="Run up to this many baseline methods at the same time. Use 1 on a single busy GPU.")
    parser.add_argument("--convergence-max-iters", type=int, default=None, help="Maximum x-axis iteration shown in the convergence plot. Defaults to --max-iters.",)
    parser.add_argument("--convergence-log-every", type=int, default=25, help="Iteration stride for baselines that support per-iteration logging.",)
    parser.add_argument("--no-convergence-plot", action="store_true", help="Disable writing the convergence-by-iteration plot.",)
    parser.add_argument(
        "--overwrite-output",
        action="store_true",
        help="Write into the exact derived output directory even if it already contains files.",
    )
    return parser


def resolve_repo_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = ROOT_DIR / resolved
    return resolved


def safe_path_token(value: str) -> str:
    token = "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in str(value).strip())
    token = token.strip("._-")
    return token or "unknown"


def snr_token(snr_db: float) -> str:
    value = float(snr_db)
    if value.is_integer():
        text = str(int(value))
    else:
        text = f"{value:g}".replace("-", "m").replace(".", "p")
    return f"snr{text}dB"


def dataset_token(data_dir: str) -> str:
    path = Path(data_dir).expanduser()
    return safe_path_token(path.name or path.parent.name or "dataset")


def run_descriptor(args: argparse.Namespace) -> str:
    return "_".join(
        [
            dataset_token(args.data_dir),
            safe_path_token(args.mask_design),
            f"snapshots{int(args.num_masks)}",
            snr_token(float(args.snr_db)),
        ]
    )


def choose_output_dir(args: argparse.Namespace) -> Path:
    base_dir = Path(args.save_dir)
    output_dir = base_dir / run_descriptor(args)
    if args.overwrite_output or not output_dir.exists() or not any(output_dir.iterdir()):
        return output_dir
    for run_index in range(2, 10000):
        candidate = base_dir / f"{run_descriptor(args)}_run{run_index:02d}"
        if not candidate.exists() or not any(candidate.iterdir()):
            return candidate
    raise RuntimeError(f"Could not find an unused output directory under {base_dir}.")


def write_run_metadata(args: argparse.Namespace, output_dir: Path) -> None:
    metadata = {
        "dataset": dataset_token(args.data_dir),
        "data_dir": args.data_dir,
        "split": args.split,
        "num_snapshots": int(args.num_masks),
        "mask_design": args.mask_design,
        "snr_db": float(args.snr_db),
        "output_dir": output_dir.as_posix(),
        "save_root": str(args.save_dir),
        "run_descriptor": run_descriptor(args),
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def b11_iteration_controls(iterations: int) -> tuple[int, int, int]:
    total_iterations = max(1, int(iterations))
    action_pack = B11_DEFAULT_ACTION_PACK if total_iterations % B11_DEFAULT_ACTION_PACK == 0 else 1
    max_episode_steps = max(1, total_iterations // action_pack)
    return max_episode_steps, action_pack, total_iterations


def cached_checkpoint_for(method_id: str, args: argparse.Namespace) -> Path | None:
    if args.train_unrolling:
        return None
    if not args.use_cached_learned_checkpoints:
        return None
    entry = LEARNED_BASELINE_CHECKPOINTS.get(method_id)
    if entry is None:
        return None

    directory, filename = entry
    candidates = []
    if method_id in {"B12", "B12B"}:
        candidates.append(resolve_repo_path(args.agent_checkpoint))
    candidates.append(resolve_repo_path(args.learned_checkpoint_root) / directory / filename)
    legacy_dir = LEGACY_UNROLLED_CHECKPOINT_DIRS.get(method_id)
    if legacy_dir is not None:
        candidates.append(resolve_repo_path("runs/unrolled_cnn") / legacy_dir / filename)

    for checkpoint in candidates:
        if checkpoint.exists():
            return checkpoint
    return None


def required_checkpoint_for(method_id: str, args: argparse.Namespace) -> Path | None:
    entry = LEARNED_BASELINE_CHECKPOINTS.get(method_id)
    if entry is None:
        return None
    directory, filename = entry
    if method_id in {"B12", "B12B"}:
        return resolve_repo_path(args.agent_checkpoint)
    return resolve_repo_path(args.learned_checkpoint_root) / directory / filename


def raise_if_failed(result: subprocess.CompletedProcess[str], command: list[str]) -> None:
    if result.returncode == 0:
        return
    raise subprocess.CalledProcessError(
        result.returncode,
        command,
        output=result.stdout,
        stderr=result.stderr,
    )


def print_failed_method_output(method_id: str, exc: subprocess.CalledProcessError) -> None:
    print(f"{method_id} failed with exit code {exc.returncode}.", flush=True)
    stdout = (exc.output or "").strip()
    stderr = (exc.stderr or "").strip()
    if stdout:
        print(f"\n{method_id} stdout:\n{stdout}", flush=True)
    if stderr:
        print(f"\n{method_id} stderr:\n{stderr}", flush=True)


def read_log(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def query_process_gpu_memory_mb(pid: int) -> float | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None

    total_mb = 0.0
    matched = False
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            row_pid = int(parts[0])
        except ValueError:
            continue
        if row_pid != pid:
            continue
        memory_text = parts[1].replace("MiB", "").strip()
        try:
            total_mb += float(memory_text)
        except ValueError:
            continue
        matched = True
    return total_mb if matched else None


def run_method(method_id: str, script: str, output_dir: Path, args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    method_dir = output_dir / method_id
    method_dir.mkdir(parents=True, exist_ok=True)
    launcher_metrics_path = method_dir / "launcher_metrics.json"
    command = [
        sys.executable,
        str(ROOT_DIR / "tools" / "profiled_baseline_runner.py"),
        "--metrics-path",
        str(launcher_metrics_path),
        "--",
        str(ROOT_DIR / script),
        "--data-dir",
        args.data_dir,
        "--split",
        args.split,
        "--save-dir",
        str(method_dir),
        "--image-size",
        str(args.image_size),
        "--num-masks",
        str(args.num_masks),
        "--mask-design",
        args.mask_design,
        "--max-samples",
        str(args.max_samples),
        "--start-index",
        str(args.start_index),
        "--seed",
        str(args.seed),
        "--precision",
        str(args.precision),
        "--device",
        args.device,
        "--snr-db",
        str(args.snr_db),
        "--save-reconstructions",
        "--no-save-figures",
    ]
    if script.endswith("B6_difffpr.py") and not args.auto_download_pretrained:
        command.append("--no-auto-download-pretrained")
    if method_id in {"B12", "B12B"} and args.stochastic_agent_eval_actions:
        command.append("--stochastic-eval-actions")
    if method_id == "B12B":
        command.extend(["--init", "bregman_spectral"])
    if method_id in MAX_ITER_METHODS:
        command.extend(["--max-iters", str(args.max_iters)])
    if method_id in B11_POLICY_METHODS and args.agent_max_iters is not None:
        max_episode_steps, action_pack, min_iters = b11_iteration_controls(args.agent_max_iters)
        command.extend(
            [
                "--max-episode-steps",
                str(max_episode_steps),
                "--action-pack",
                str(action_pack),
                "--min-iters",
                str(min_iters),
            ]
        )
    if method_id in {"B12", "B12B"} and args.agent_max_iters is not None:
        command.extend(["--max-iters", str(args.agent_max_iters)])
    if method_id in TRAIN_BATCH_SIZE_METHODS and args.train_batch_size is not None:
        command.extend(["--train-batch-size", str(args.train_batch_size)])
    if method_id in TRAIN_BATCH_SIZE_METHODS and args.train_epochs is not None:
        command.extend(["--train-epochs", str(args.train_epochs)])
    if method_id == "B13" and args.extra_train_epochs is not None:
        command.extend(["--extra-train-epochs", str(args.extra_train_epochs)])
    if method_id in TRAIN_BATCH_SIZE_METHODS and args.max_train_samples is not None:
        command.extend(["--max-train-samples", str(args.max_train_samples)])
    if method_id in EVAL_BATCH_SIZE_METHODS and args.eval_batch_size is not None:
        command.extend(["--eval-batch-size", str(args.eval_batch_size)])
    if method_id in {"B8A", "B8B", "B9A", "B9B", "B10A", "B10B", "B13"} and args.unrolled_num_layers is not None:
        command.extend(["--num-layers", str(args.unrolled_num_layers)])
    if method_id in LOG_EVERY_METHODS:
        command.extend(["--log-every", str(args.convergence_log_every)])

    if method_id in B11_POLICY_METHODS:
        pass
    elif method_id in LEARNED_BASELINE_CHECKPOINTS and args.train_unrolling:
        if method_id in RETRAINABLE_LEARNED_BASELINES:
            command.append("--retrain")
    else:
        checkpoint = cached_checkpoint_for(method_id, args)
        if checkpoint is not None:
            command.extend(["--checkpoint", str(checkpoint), "--eval-only"])
        elif args.use_cached_learned_checkpoints and method_id in LEARNED_BASELINE_CHECKPOINTS:
            expected = required_checkpoint_for(method_id, args)
            raise FileNotFoundError(
                f"{method_id} is a checkpointed baseline and no checkpoint was found. "
                f"Expected checkpoint: {expected}. Create it separately once, use --train-unrolling to retrain it, "
                "or pass --no-use-cached-learned-checkpoints."
            )

    print(f"Running {method_id}: {script}", flush=True)
    log_dir = output_dir / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / f"{method_id}_stdout.log"
    stderr_path = log_dir / f"{method_id}_stderr.log"
    peak_gpu_memory_mb: float | None = None
    poll_interval_sec = 0.2
    with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open("w", encoding="utf-8") as stderr_handle:
        process = subprocess.Popen(command, cwd=ROOT_DIR, stdout=stdout_handle, stderr=stderr_handle, text=True)
        while True:
            current_gpu_memory_mb = query_process_gpu_memory_mb(process.pid)
            if current_gpu_memory_mb is not None:
                peak_gpu_memory_mb = max(peak_gpu_memory_mb or 0.0, current_gpu_memory_mb)
            returncode = process.poll()
            if returncode is not None:
                current_gpu_memory_mb = query_process_gpu_memory_mb(process.pid)
                if current_gpu_memory_mb is not None:
                    peak_gpu_memory_mb = max(peak_gpu_memory_mb or 0.0, current_gpu_memory_mb)
                break
            time.sleep(poll_interval_sec)
    launcher_metrics = {
        "nvidia_smi_peak_gpu_memory_mb": peak_gpu_memory_mb,
        "nvidia_smi_gpu_memory_poll_interval_sec": poll_interval_sec,
    }
    if launcher_metrics_path.exists():
        try:
            wrapper_metrics = json.loads(launcher_metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            wrapper_metrics = {}
        launcher_metrics = {**wrapper_metrics, **launcher_metrics}
    if launcher_metrics.get("peak_gpu_memory_mb") is None:
        launcher_metrics["peak_gpu_memory_mb"] = peak_gpu_memory_mb
        launcher_metrics["peak_gpu_memory_metric"] = "nvidia_smi_peak_gpu_memory_mb"
    with launcher_metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(launcher_metrics, handle, indent=2)
    if returncode != 0:
        raise subprocess.CalledProcessError(
            returncode,
            command,
            output=read_log(stdout_path),
            stderr=read_log(stderr_path),
        )
    return method_dir / "report.json", launcher_metrics


def load_report(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run_and_load_method(
    method: tuple[str, str, str],
    output_dir: Path,
    args: argparse.Namespace,
) -> tuple[str, str, Path, dict[str, Any], dict[str, Any]]:
    method_id, method_name, script = method
    method_dir = output_dir / method_id
    report_path, launcher_metrics = run_method(method_id, script, output_dir, args)
    report = load_report(report_path)
    report["launcher_metrics"] = launcher_metrics
    return method_id, method_name, method_dir, report, method_row(method_id, method_name, report)


def format_parameters(config: dict[str, Any]) -> str:
    parts = []
    for key in PARAMETER_KEYS:
        value = config.get(key)
        if value is None:
            continue
        parts.append(f"{key}={value}")
    return ", ".join(parts)


def method_row(method_id: str, method_name: str, report: dict[str, Any]) -> dict[str, Any]:
    rows = report.get("rows", [])
    psnrs = [float(row["phase_psnr_db"]) for row in rows]
    iterations = [int(row.get("iterations", 0)) for row in rows]
    runtimes = [float(row["runtime_sec"]) for row in rows if row.get("runtime_sec") is not None]
    summary = report.get("summary", {})
    launcher_metrics = report.get("launcher_metrics", {})
    peak_gpu_memory_mb = launcher_metrics.get("peak_gpu_memory_mb")
    return {
        "method": method_id,
        "name": method_name,
        "parameters": format_parameters(report.get("config", {})),
        "iterations": max(iterations) if iterations else int(report.get("config", {}).get("max_iters", 0)),
        "mean_psnr": float(summary.get("phase_psnr_db_mean", mean_float(psnrs))),
        "psnr_std": float(summary.get("phase_psnr_db_std", float("nan"))),
        "inference_time_sec": float(summary.get("runtime_sec_mean", mean_float(runtimes))),
        "peak_gpu_memory_mb": float(peak_gpu_memory_mb) if peak_gpu_memory_mb is not None else float("nan"),
    }


def print_table(rows: list[dict[str, Any]]) -> None:
    widths = {
        "method": max(len("method"), *(len(str(row["method"])) for row in rows)),
        "name": max(len("name"), *(len(str(row["name"])) for row in rows)),
        "parameters": min(92, max(len("parameters"), *(len(str(row["parameters"])) for row in rows))),
        "iterations": len("iterations"),
        "mean_psnr": len("mean_psnr"),
        "psnr_std": len("psnr_std"),
        "inference_time_sec": len("infer_s"),
        "peak_gpu_memory_mb": len("gpu_mb"),
    }
    print("\nFinal baseline comparison")
    print(
        f"{'method':<{widths['method']}}  {'name':<{widths['name']}}  "
        f"{'parameters':<{widths['parameters']}}  {'iterations':>10}  {'mean_psnr':>9}  "
        f"{'psnr_std':>8}  {'infer_s':>8}  {'gpu_mb':>8}"
    )
    print("-" * (sum(widths.values()) + 38))
    for row in rows:
        params = str(row["parameters"])
        if len(params) > widths["parameters"]:
            params = params[: widths["parameters"] - 3] + "..."
        print(
            f"{row['method']:<{widths['method']}}  {row['name']:<{widths['name']}}  "
            f"{params:<{widths['parameters']}}  {int(row['iterations']):>10}  "
            f"{float(row['mean_psnr']):>9.2f}  {float(row['psnr_std']):>8.2f}  "
            f"{float(row['inference_time_sec']):>8.3f}  {float(row['peak_gpu_memory_mb']):>8.1f}"
        )


def write_table_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "method",
                "name",
                "parameters",
                "iterations",
                "mean_psnr",
                "psnr_std",
                "inference_time_sec",
                "peak_gpu_memory_mb",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def mean_float(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


def aggregate_iteration_points(points: list[tuple[int, float]]) -> list[tuple[int, float]]:
    grouped: dict[int, list[float]] = {}
    for iteration, psnr in points:
        grouped.setdefault(int(iteration), []).append(float(psnr))
    return [(iteration, mean_float(values)) for iteration, values in sorted(grouped.items())]


def maybe_float(value: Any) -> float | None:
    if value in {None, ""}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def std_float(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean_value = mean_float(values)
    return float((sum((value - mean_value) ** 2 for value in values) / len(values)) ** 0.5)


def write_dict_rows_csv(rows: list[dict[str, Any]], path: Path, preferred_fields: list[str]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    extra_fields = sorted({key for row in rows for key in row.keys()} - set(preferred_fields))
    fieldnames = [field for field in preferred_fields if any(field in row for row in rows)] + extra_fields
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def add_b11_hyperparameter_rows(
    method_id: str,
    method_name: str,
    report: dict[str, Any],
    trace_rows: list[dict[str, Any]],
) -> None:
    for sample in report.get("rows", []):
        sample_index = sample.get("sample_index")
        for item in sample.get("policy_trace", []):
            row = {
                "method": method_id,
                "name": method_name,
                "source": "policy_trace",
                "sample_index": sample_index,
                "step": item.get("decision_step"),
                "iteration_start": item.get("iteration_start"),
                "iteration_end": item.get("iteration_end"),
                "sigma": item.get("sigma"),
                "mu": item.get("mu"),
                "denoise_mix": item.get("denoise_mix"),
                "residual_before": item.get("residual_before"),
                "residual_after": item.get("residual_after"),
                "residual_improvement": item.get("residual_improvement"),
                "primal_residual": item.get("primal_residual"),
                "dual_residual": item.get("dual_residual"),
                "no_improve_count": item.get("no_improve_count"),
            }
            trace_rows.append(row)


def add_b12_hyperparameter_rows(
    method_id: str,
    method_name: str,
    method_dir: Path,
    trace_rows: list[dict[str, Any]],
) -> None:
    action_trace_path = method_dir / "action_trace.csv"
    if not action_trace_path.exists():
        return
    with action_trace_path.open("r", encoding="utf-8", newline="") as handle:
        for item in csv.DictReader(handle):
            trace_rows.append(
                {
                    "method": method_id,
                    "name": method_name,
                    "source": "action_trace",
                    "sample_index": item.get("sample_index"),
                    "step": item.get("step"),
                    "solver": item.get("solver"),
                    "likelihood": item.get("likelihood"),
                    "prior": item.get("prior"),
                    "step_size": item.get("step_size"),
                    "admm_rho": item.get("admm_rho"),
                    "raar_beta": item.get("raar_beta"),
                    "prior_strength": item.get("prior_strength"),
                    "psnr": item.get("psnr"),
                    "canonical_loss": item.get("canonical_loss"),
                    "active_loss": item.get("active_loss"),
                    "reward": item.get("reward"),
                }
            )


def summarize_hyperparameter_rows(trace_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    numeric_fields = [
        "sigma",
        "mu",
        "denoise_mix",
        "residual_before",
        "residual_after",
        "residual_improvement",
        "primal_residual",
        "dual_residual",
        "step_size",
        "admm_rho",
        "raar_beta",
        "prior_strength",
        "psnr",
        "canonical_loss",
        "active_loss",
        "reward",
    ]
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in trace_rows:
        key = (str(row.get("method")), str(row.get("name")), str(row.get("step")))
        grouped.setdefault(key, []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for (method_id, method_name, step), rows in sorted(grouped.items(), key=lambda item: (item[0][0], int(float(item[0][2])) if item[0][2] not in {"None", ""} else -1)):
        summary: dict[str, Any] = {
            "method": method_id,
            "name": method_name,
            "step": step,
            "num_rows": len(rows),
        }
        for field in numeric_fields:
            values = [value for value in (maybe_float(row.get(field)) for row in rows) if value is not None]
            if values:
                summary[f"{field}_mean"] = mean_float(values)
                summary[f"{field}_std"] = std_float(values)
        for field in ["solver", "likelihood", "prior"]:
            counts: dict[str, int] = {}
            for row in rows:
                value = row.get(field)
                if value not in {None, ""}:
                    counts[str(value)] = counts.get(str(value), 0) + 1
            if counts:
                summary[f"{field}_counts"] = json.dumps(counts, sort_keys=True)
        summary_rows.append(summary)
    return summary_rows


def save_hyperparameter_traces(method_reports: list[tuple[str, str, Path, dict[str, Any]]], output_dir: Path) -> None:
    trace_rows: list[dict[str, Any]] = []
    for method_id, method_name, method_dir, report in method_reports:
        if method_id in {"B11A", "B11B"}:
            add_b11_hyperparameter_rows(method_id, method_name, report, trace_rows)
        elif method_id in {"B12", "B12B"}:
            add_b12_hyperparameter_rows(method_id, method_name, method_dir, trace_rows)

    preferred_trace_fields = [
        "method",
        "name",
        "source",
        "sample_index",
        "step",
        "iteration_start",
        "iteration_end",
        "solver",
        "likelihood",
        "prior",
        "sigma",
        "mu",
        "denoise_mix",
        "step_size",
        "admm_rho",
        "raar_beta",
        "prior_strength",
        "residual_before",
        "residual_after",
        "residual_improvement",
        "primal_residual",
        "dual_residual",
        "psnr",
        "canonical_loss",
        "active_loss",
        "reward",
        "no_improve_count",
    ]
    write_dict_rows_csv(trace_rows, output_dir / "hyperparameter_trace.csv", preferred_trace_fields)

    summary_rows = summarize_hyperparameter_rows(trace_rows)
    preferred_summary_fields = [
        "method",
        "name",
        "step",
        "num_rows",
        "sigma_mean",
        "sigma_std",
        "mu_mean",
        "mu_std",
        "denoise_mix_mean",
        "denoise_mix_std",
        "step_size_mean",
        "step_size_std",
        "admm_rho_mean",
        "admm_rho_std",
        "raar_beta_mean",
        "raar_beta_std",
        "prior_strength_mean",
        "prior_strength_std",
        "psnr_mean",
        "psnr_std",
        "residual_before_mean",
        "residual_after_mean",
        "solver_counts",
        "likelihood_counts",
        "prior_counts",
    ]
    write_dict_rows_csv(summary_rows, output_dir / "hyperparameter_summary.csv", preferred_summary_fields)


def convergence_from_report(report: dict[str, Any], method_dir: Path) -> tuple[list[tuple[int, float]], str]:
    rows = report.get("rows", [])
    points: list[tuple[int, float]] = []
    source = "final_only"

    init_values = [float(row["init_phase_psnr_db"]) for row in rows if row.get("init_phase_psnr_db") is not None]
    if init_values:
        points.append((0, mean_float(init_values)))

    report_logs = report.get("logs", [])
    if report_logs:
        for sample in report_logs:
            for item in sample.get("logs", []):
                if item.get("iteration") is not None and item.get("phase_psnr_db") is not None:
                    points.append((int(item["iteration"]), float(item["phase_psnr_db"])))
        if len(points) > (1 if init_values else 0):
            return aggregate_iteration_points(points), "report_logs"

    action_trace_path = method_dir / "action_trace.csv"
    if action_trace_path.exists():
        with action_trace_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if row.get("step") not in {None, ""} and row.get("psnr") not in {None, ""}:
                    points.append((int(row["step"]) + 1, float(row["psnr"])))
        if len(points) > (1 if init_values else 0):
            return aggregate_iteration_points(points), "action_trace"

    final_values = [float(row["phase_psnr_db"]) for row in rows if row.get("phase_psnr_db") is not None]
    if final_values:
        iterations = [int(row.get("iterations", 0)) for row in rows if row.get("iterations") is not None]
        final_iteration = max(iterations) if iterations else int(report.get("config", {}).get("max_iters", 0) or 0)
        points.append((final_iteration, mean_float(final_values)))

    return aggregate_iteration_points(points), source


def save_convergence_plot(
    method_reports: list[tuple[str, str, Path, dict[str, Any]]],
    output_dir: Path,
    max_iter: int,
) -> Path | None:
    series: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for method_id, method_name, method_dir, report in method_reports:
        points, source = convergence_from_report(report, method_dir)
        points = [(iteration, psnr) for iteration, psnr in points if iteration <= int(max_iter)]
        if not points:
            continue
        series.append({"method": method_id, "name": method_name, "source": source, "points": points})
        for iteration, psnr in points:
            csv_rows.append(
                {
                    "method": method_id,
                    "name": method_name,
                    "iteration": iteration,
                    "mean_phase_psnr_db": psnr,
                    "source": source,
                }
            )

    if not series:
        return None

    csv_path = output_dir / "convergence_by_iteration.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "name", "iteration", "mean_phase_psnr_db", "source"])
        writer.writeheader()
        writer.writerows(csv_rows)

    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(11.0, 6.4))
    for item in series:
        points = item["points"]
        xs = [iteration for iteration, _ in points]
        ys = [psnr for _, psnr in points]
        marker = "o" if len(points) <= 2 else None
        linestyle = "--" if item["source"] == "final_only" else "-"
        axis.plot(xs, ys, marker=marker, linestyle=linestyle, linewidth=1.7, markersize=4.0, label=item["method"])

    axis.set_xlim(left=0, right=max(1, int(max_iter)))
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Mean phase PSNR (dB)")
    axis.set_title("Baseline convergence by iteration")
    axis.grid(True, alpha=0.25)
    axis.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    output_path = output_dir / "convergence_by_iteration.png"
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_comparison_image(
    method_reports: list[tuple[str, str, Path, dict[str, Any]]],
    output_dir: Path,
    image_size: int,
    sample_index: int,
) -> Path:
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))
    import matplotlib.pyplot as plt

    panels = []
    gt_gray = None
    x_true = None

    for method_id, method_name, method_dir, report in method_reports:
        recon_path = method_dir / "reconstructions" / f"sample_{sample_index:06d}.pt"
        if not recon_path.exists():
            continue
        payload = torch.load(recon_path, map_location="cpu")
        if x_true is None:
            x_true = payload["x_true"]
            gt_gray = (torch.angle(x_true).reshape(image_size, image_size) + torch.pi) / (2.0 * torch.pi)
        x_hat = payload["x_hat"]
        x_aligned = align_to_ground_truth(x_hat, x_true)
        row = next(
            item for item in report["rows"] if int(item["sample_index"]) == sample_index
        )
        image = branch_aligned_phase_display(x_aligned, x_true, gt_gray.reshape(1, -1), image_size)
        panels.append((method_id, method_name, float(row["phase_psnr_db"]), image))

    if x_true is None or gt_gray is None:
        raise FileNotFoundError(f"No reconstructions found for sample {sample_index:06d}.")

    panel_count = len(panels) + 1
    cols = min(4, panel_count)
    rows = (panel_count + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 4.2 * rows))
    axes_list = list(axes.reshape(-1)) if hasattr(axes, "reshape") else [axes]

    axes_list[0].imshow(gt_gray.reshape(image_size, image_size), cmap="gray", vmin=0.0, vmax=1.0)
    axes_list[0].set_title("GT")
    axes_list[0].axis("off")

    for axis, (method_id, method_name, psnr, image) in zip(axes_list[1:], panels):
        axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(f"{method_id}: {method_name}\nPSNR={psnr:.2f} dB")
        axis.axis("off")

    for axis in axes_list[panel_count:]:
        axis.axis("off")

    fig.suptitle(f"Baseline final comparison - sample {sample_index:06d}", fontsize=14)
    fig.tight_layout()
    output_path = output_dir / f"comparison_sample_{sample_index:06d}.png"
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    args = build_parser().parse_args()
    output_dir = choose_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_run_metadata(args, output_dir)
    print(f"Writing run outputs to: {output_dir}", flush=True)

    requested = None
    if args.methods.lower() != "all":
        requested = {item.strip().upper() for item in args.methods.split(",") if item.strip()}
    available_methods = METHODS
    methods = METHODS if requested is None else [method for method in available_methods if method[0].upper() in requested]
    if not methods:
        raise ValueError(f"No matching methods selected from --methods={args.methods!r}.")
    if requested is not None:
        missing = requested - {method[0].upper() for method in methods}
        if missing:
            raise ValueError(f"Unknown method ids in --methods: {', '.join(sorted(missing))}")

    method_reports: list[tuple[str, str, Path, dict[str, Any]]] = []
    table_rows: list[dict[str, Any]] = []
    results_by_method: dict[str, tuple[str, str, Path, dict[str, Any], dict[str, Any]]] = {}
    parallel_methods = max(1, int(args.parallel_methods))
    if parallel_methods == 1 or len(methods) <= 1:
        for method in methods:
            method_id = method[0]
            try:
                results_by_method[method_id] = run_and_load_method(method, output_dir, args)
            except subprocess.CalledProcessError as exc:
                print_failed_method_output(method_id, exc)
                if not args.continue_on_error:
                    raise
                print("Continuing.", flush=True)
            except FileNotFoundError as exc:
                print(str(exc), flush=True)
                if not args.continue_on_error:
                    raise SystemExit(1) from exc
                print("Continuing.", flush=True)
    else:
        print(f"Running up to {parallel_methods} baseline methods in parallel.", flush=True)
        with ThreadPoolExecutor(max_workers=parallel_methods) as executor:
            futures = {executor.submit(run_and_load_method, method, output_dir, args): method for method in methods}
            for future in as_completed(futures):
                method = futures[future]
                method_id = method[0]
                try:
                    results_by_method[method_id] = future.result()
                except subprocess.CalledProcessError as exc:
                    print_failed_method_output(method_id, exc)
                    if not args.continue_on_error:
                        raise
                    print("Continuing.", flush=True)
                except FileNotFoundError as exc:
                    print(str(exc), flush=True)
                    if not args.continue_on_error:
                        raise SystemExit(1) from exc
                    print("Continuing.", flush=True)

    for method_id, _, _ in methods:
        result = results_by_method.get(method_id)
        if result is None:
            continue
        result_method_id, method_name, method_dir, report, table_row = result
        method_reports.append((result_method_id, method_name, method_dir, report))
        table_rows.append(table_row)

    print_table(table_rows)
    write_table_csv(table_rows, output_dir / "comparison_table.csv")
    with (output_dir / "comparison_table.json").open("w", encoding="utf-8") as handle:
        json.dump(table_rows, handle, indent=2)

    save_hyperparameter_traces(method_reports, output_dir)

    if not args.no_convergence_plot:
        convergence_max_iters = args.convergence_max_iters if args.convergence_max_iters is not None else args.max_iters
        save_convergence_plot(method_reports, output_dir, convergence_max_iters)

    plot_sample = int(args.start_index) + int(args.plot_sample_offset)
    save_comparison_image(method_reports, output_dir, args.image_size, plot_sample)


if __name__ == "__main__":
    main()
