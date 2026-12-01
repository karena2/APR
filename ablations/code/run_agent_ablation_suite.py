from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "Agent" / "runner.py"
NEAR_FIELD_RUNNER = Path(__file__).with_name("run_near_field_evaluation.py")
SUPPORT_PATCH = Path(__file__).with_name("agent_support.patch")


@dataclass(frozen=True)
class Ablation:
    name: str
    train: bool
    extra: tuple[str, ...] = ()
    reference_checkpoint: str | None = None


ABLATIONS = (
    Ablation("A0_full_B12_reference", False, reference_checkpoint="runs/baselines/B12_agentic_selector/controller.pt"),
    Ablation("A1_fixed_solver_unrolled_raf", True, ("--solver-portfolio", "unrolled_raf")),
    Ablation("A2_fixed_likelihood_amplitude", True, ("--likelihood-portfolio", "amplitude")),
    Ablation("A3_fixed_prior_drunet", True, ("--prior-portfolio", "drunet_legacy")),
    Ablation("A4_fixed_hyperparameters", True, ("--fixed-continuous-actions",)),
    Ablation(
        "A5_nonlearned_library_only",
        True,
        (
            "--solver-portfolio", "raar", "admm", "amplitude_flow",
            "--likelihood-portfolio", "robust", "amplitude",
            "--prior-portfolio", "none", "tv_legacy",
        ),
    ),
    Ablation(
        "A6_hyperparameters_only",
        True,
        (
            "--solver-portfolio", "unrolled_raf",
            "--likelihood-portfolio", "amplitude",
            "--prior-portfolio", "drunet_legacy",
        ),
    ),
    Ablation("A7_random_library", False, ("--random-library-actions", "--fixed-continuous-actions")),
)
ITERATION_BUDGETS = (25, 50, 100, 200, 400, 600, 800, 1000)
NEAR_FIELD_DISTANCES_MM = (160.0,)


def ensure_agent_support() -> None:
    controller_text = (ROOT / "Agent" / "controller.py").read_text(encoding="utf-8")
    runner_text = RUNNER.read_text(encoding="utf-8")
    if "fixed_continuous_actions: bool" in controller_text and "--random-library-actions" in runner_text:
        return
    patch_lines = SUPPORT_PATCH.read_text(encoding="utf-8").splitlines()
    file_hunks: dict[str, list[list[str]]] = {}
    current_file: str | None = None
    current_hunk: list[str] | None = None
    for line in patch_lines:
        if line.startswith("diff --git a/"):
            current_file = line.split(" b/", 1)[1]
            file_hunks.setdefault(current_file, [])
            current_hunk = None
        elif line.startswith("@@"):
            if current_file is None:
                raise RuntimeError("Malformed portable support patch: hunk has no target file.")
            current_hunk = []
            file_hunks[current_file].append(current_hunk)
        elif current_hunk is not None and line[:1] in {" ", "+", "-"}:
            current_hunk.append(line)
    for relative_path, hunks in file_hunks.items():
        target = ROOT / relative_path
        source = target.read_text(encoding="utf-8").splitlines()
        for hunk in hunks:
            old = [line[1:] for line in hunk if line.startswith((" ", "-"))]
            new = [line[1:] for line in hunk if line.startswith((" ", "+"))]
            match = next(
                (index for index in range(len(source) - len(old) + 1) if source[index : index + len(old)] == old),
                None,
            )
            if match is None:
                raise RuntimeError(
                    f"Could not install ablation support: expected source block was not found in {relative_path}."
                )
            source[match : match + len(old)] = new
        target.write_text("\n".join(source) + "\n", encoding="utf-8")
    print("Installed ablation support in Agent/controller.py and Agent/runner.py", flush=True)


def common(args: argparse.Namespace) -> list[str]:
    return [
        "--data-dir", str(args.data_dir),
        "--image-size", "256",
        "--num-masks", "1",
        "--mask-design", "uniform_phase",
        "--snr-db", "30",
        "--seed", str(args.seed),
        "--device", args.device,
        "--precision", "32",
        "--init", "truncated_spectral",
        "--init-power-iters", "100",
        "--init-project",
        "--step-size", "0.01",
        "--admm-rho", "3.5",
        "--raar-beta", "0.55",
        "--prior-strength", "0.0",
        "--solver-portfolio", "raar", "admm", "amplitude_flow", "unrolled_raf",
        "--likelihood-portfolio", "robust", "amplitude",
        "--prior-portfolio", "none", "drunet_legacy", "tv_legacy",
        "--learned-action-checkpoint", "runs/baselines/B8A_unrolled_raf/checkpoint.pt",
        "--stochastic-eval-actions",
        "--no-save-figures",
    ]


def execute(command: list[str], log_path: Path, dry_run: bool) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("\n" + subprocess.list2cmdline(command), flush=True)
    if dry_run:
        return
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command)
    print(f"Completed in {(time.perf_counter() - started) / 3600:.2f} hours", flush=True)


def train_cmd(args: argparse.Namespace, item: Ablation, folder: Path) -> list[str]:
    return [
        sys.executable, str(RUNNER), *common(args), *item.extra,
        "--save-dir", str(folder / "training"),
        "--checkpoint", str(folder / "training" / "controller.pt"),
        "--train-split", "train",
        "--split", "validation",
        "--max-train-samples", str(args.train_samples),
        "--train-batch-size", str(args.train_batch_size),
        "--train-epochs", "10",
        "--val-every", "1",
        "--val-samples", str(args.val_samples),
        "--max-samples", str(args.val_samples),
        "--max-iters", "24",
        "--retrain",
    ]


def eval_cmd(
    args: argparse.Namespace,
    item: Ablation,
    checkpoint: Path | None,
    iterations: int,
    folder: Path,
) -> list[str]:
    command = [
        sys.executable, str(RUNNER), *common(args), *item.extra,
        "--save-dir", str(folder),
        "--split", "validation",
        "--start-index", "0",
        "--max-samples", str(args.eval_samples),
        "--eval-batch-size", str(args.eval_batch_size),
        "--max-iters", str(iterations),
        "--eval-only",
    ]
    if checkpoint is not None:
        command.extend(("--checkpoint", str(checkpoint)))
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FFHQ-256, L=1, 30 dB B12 ablations.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ffhq256"))
    parser.add_argument("--output-root", type=Path, default=Path("ablations/runs"))
    parser.add_argument("--experiments", nargs="+", default=[x.name for x in ABLATIONS])
    parser.add_argument("--train-samples", type=int, default=10000)
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--val-samples", type=int, default=10)
    parser.add_argument("--eval-samples", type=int, default=500)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--include-iteration-budget", action="store_true")
    parser.add_argument("--include-near-field", action="store_true")
    parser.add_argument(
        "--near-field-only",
        action="store_true",
        help="Run only the A0 near-field evaluations; skip training and standard far-field evaluations.",
    )
    parser.add_argument("--near-field-wavelength-nm", type=float, default=670.0)
    parser.add_argument("--near-field-pixel-pitch-um", type=float, default=6.5)
    parser.add_argument("--near-field-samples", type=int, default=50)
    parser.add_argument("--near-field-batch-size", type=int, default=10)
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_agent_support()
    catalog = {x.name: x for x in ABLATIONS}
    unknown = sorted(set(args.experiments) - set(catalog))
    if unknown:
        raise SystemExit(f"Unknown experiments: {', '.join(unknown)}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": "FFHQ-256 validation", "mask": "uniform_phase", "snapshots": 1,
        "snr_db": 30, "training_epochs": 10, "training_rollout_iterations": 24,
        "paper_evaluation_iterations": 600, "evaluation_samples": args.eval_samples,
        "experiments": args.experiments,
    }
    (args.output_root / "suite_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if not args.near_field_only:
        for name in args.experiments:
            item = catalog[name]
            folder = args.output_root / name
            if item.train:
                checkpoint: Path | None = folder / "training" / "controller.pt"
                if not args.skip_training and not (args.skip_existing and checkpoint.exists()):
                    execute(train_cmd(args, item, folder), folder / "training.log", args.dry_run)
            elif item.reference_checkpoint:
                checkpoint = Path(item.reference_checkpoint)
            else:
                checkpoint = None
            output = folder / "evaluation_600"
            if not (args.skip_existing and (output / "report.json").exists()):
                execute(eval_cmd(args, item, checkpoint, 600, output), folder / "evaluation_600.log", args.dry_run)

    if args.include_iteration_budget:
        item = catalog["A0_full_B12_reference"]
        checkpoint = Path(item.reference_checkpoint or "")
        for iterations in ITERATION_BUDGETS:
            output = args.output_root / "iteration_budget" / f"I{iterations:04d}"
            if args.skip_existing and (output / "report.json").exists():
                continue
            execute(
                eval_cmd(args, item, checkpoint, iterations, output),
                args.output_root / "iteration_budget" / f"I{iterations:04d}.log",
                args.dry_run,
            )

    if args.include_near_field or args.near_field_only:
        item = catalog["A0_full_B12_reference"]
        checkpoint = Path(item.reference_checkpoint or "")
        for distance_mm in NEAR_FIELD_DISTANCES_MM:
            label = f"z{distance_mm:g}mm".replace(".", "p")
            output = args.output_root / "near_field" / label
            if args.skip_existing and (output / "report.json").exists():
                continue
            command = eval_cmd(args, item, checkpoint, 600, output)
            command[1] = str(NEAR_FIELD_RUNNER)
            command[command.index("--max-samples") + 1] = str(args.near_field_samples)
            command[command.index("--eval-batch-size") + 1] = str(args.near_field_batch_size)
            command[2:2] = [
                "--near-field-wavelength-m", str(args.near_field_wavelength_nm * 1e-9),
                "--near-field-pixel-pitch-m", str(args.near_field_pixel_pitch_um * 1e-6),
                "--near-field-distance-m", str(distance_mm * 1e-3),
            ]
            execute(command, args.output_root / "near_field" / f"{label}.log", args.dry_run)


if __name__ == "__main__":
    main()
