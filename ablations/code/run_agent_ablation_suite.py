"""Ablations and controls of the APR agent.

Reproduces the two ablation tables of the paper (appendix "Ablations and Controls"):

  * retrained controllers A0-A6 (10 epochs each), the main 30-epoch policy A0-dagger and random switching A7;
  * "library restriction without retraining": one component of the frozen A0 policy is forced at every
    iteration (experiments A0E_*).

Protocol of the paper, the default here: FFHQ-256, training with L = 4 uniform-phase snapshots at 30 dB
(10,000 images, batch 128, rollouts of 24 iterations), evaluation with L = 1 on the first 20 validation images,
600 iterations, sampled actions, seed 0.

    python ablations/code/run_agent_ablation_suite.py --skip-existing            # everything
    python ablations/code/run_agent_ablation_suite.py --skip-training --weights-root weights/ablations
    python ablations/code/run_agent_ablation_suite.py --near-field-only          # A0-dagger with the near-field model
    python ablations/code/run_agent_ablation_suite.py --dry-run                  # print the commands

With --weights-root, the controllers of the retrained experiments are read from
<weights-root>/<experiment>/controller.pt instead of being trained.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Training settings of the APR policy (action ranges, PPO hyperparameters, library). Every experiment starts from
# them, so that a controller is trained and evaluated with the action ranges of the main policy.
from baselines.B12_agentic_selector import B12_DEFAULT_ARGS  # noqa: E402
# The runner is started as a module from the repository root, so that the packages of the repository resolve.
RUNNER = ("-m", "Agent.runner")
NEAR_FIELD_RUNNER = (str(Path(__file__).with_name("run_near_field_evaluation.py")),)
MAIN_POLICY = "runs/baselines/B12_agentic_selector/controller.pt"
REFERENCE_10_EPOCHS = "A0_full_agent_retrained"


@dataclass(frozen=True)
class Ablation:
    name: str
    train: bool
    extra: tuple[str, ...] = ()
    reference_checkpoint: str | None = None
    # controller of another experiment of this suite, evaluated with the extra options (no training)
    controller_of: str | None = None


ABLATIONS = (
    # A0-dagger: the policy used in the rest of the paper (30 epochs)
    Ablation("A0_full_B12_reference", False, reference_checkpoint=MAIN_POLICY),
    # A0: the full agent retrained for 10 epochs, the matched reference of A1-A6
    Ablation(REFERENCE_10_EPOCHS, True),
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
            # the learned controls act on the operator: the Unrolled RAF update takes the step chosen by the agent
            "--learned-action-use-agent-step",
        ),
    ),
    # random switching uses the fixed controls of A4 with a prior strength of 0.01, so that the priors act
    Ablation(
        "A7_random_library",
        False,
        ("--random-library-actions", "--fixed-continuous-actions", "--prior-strength", "0.01"),
    ),
    # Library restriction without retraining: one component of the frozen A0 policy is forced.
    Ablation("A0E_solver_raar", False, ("--force-solver", "raar"), controller_of=REFERENCE_10_EPOCHS),
    Ablation("A0E_solver_admm", False, ("--force-solver", "admm"), controller_of=REFERENCE_10_EPOCHS),
    Ablation("A0E_solver_amplitude_flow", False, ("--force-solver", "amplitude_flow"), controller_of=REFERENCE_10_EPOCHS),
    Ablation("A0E_solver_unrolled_raf", False, ("--force-solver", "unrolled_raf"), controller_of=REFERENCE_10_EPOCHS),
    Ablation("A0E_likelihood_robust", False, ("--force-likelihood", "robust"), controller_of=REFERENCE_10_EPOCHS),
    Ablation("A0E_likelihood_amplitude", False, ("--force-likelihood", "amplitude"), controller_of=REFERENCE_10_EPOCHS),
    Ablation("A0E_prior_none", False, ("--force-prior", "none"), controller_of=REFERENCE_10_EPOCHS),
    Ablation("A0E_prior_drunet", False, ("--force-prior", "drunet_legacy"), controller_of=REFERENCE_10_EPOCHS),
    Ablation("A0E_prior_tv", False, ("--force-prior", "tv_legacy"), controller_of=REFERENCE_10_EPOCHS),
)
NEAR_FIELD_DISTANCES_MM = (160.0,)


MAIN_UNROLLED_RAF = Path("runs/baselines/B8A_unrolled_raf/checkpoint.pt")


def learned_action(args: argparse.Namespace, item: Ablation) -> Path:
    """Unrolled RAF checkpoint of an experiment.

    The released ablation controllers were trained with a second training run of Unrolled RAF, released as
    <weights-root>/B8A_unrolled_raf/checkpoint.pt; they are evaluated with it. The main policy, and every
    controller trained here, uses the checkpoint of the main experiments.
    """
    if args.learned_action_checkpoint is not None:
        return args.learned_action_checkpoint
    if args.weights_root is not None and item.reference_checkpoint is None:
        candidate = args.weights_root / "B8A_unrolled_raf" / "checkpoint.pt"
        if candidate.exists() or (ROOT / candidate).exists():
            return candidate
    return MAIN_UNROLLED_RAF


def common(args: argparse.Namespace, item: Ablation, *, training: bool) -> list[str]:
    num_masks = args.train_num_masks if training else args.eval_num_masks
    mask_design = args.train_mask_design if training else args.eval_mask_design
    return [
        *B12_DEFAULT_ARGS,
        "--data-dir", str(args.data_dir),
        "--image-size", "256",
        "--num-masks", str(num_masks),
        "--mask-design", mask_design,
        "--snr-db", "30",
        "--seed", str(args.seed),
        "--action-seed", str(args.seed),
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
        "--learned-action-checkpoint", str(learned_action(args, item)),
        "--stochastic-eval-actions",
        "--no-save-figures",
    ]


def execute(command: list[str], log_path: Path, dry_run: bool) -> None:
    print("\n" + subprocess.list2cmdline(command), flush=True)
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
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
        sys.executable, *RUNNER, *common(args, item, training=True), *item.extra,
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
    runner: tuple[str, ...] = RUNNER,
) -> list[str]:
    command = [
        sys.executable, *runner, *common(args, item, training=False), *item.extra,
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


def trained_checkpoint(args: argparse.Namespace, name: str) -> Path:
    if args.weights_root is not None:
        return args.weights_root / name / "controller.pt"
    return args.output_root / name / "training" / "controller.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ablations and controls of the APR agent (FFHQ-256, 30 dB).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ffhq256"))
    parser.add_argument("--output-root", type=Path, default=Path("ablations/runs"))
    parser.add_argument("--experiments", nargs="+", default=[x.name for x in ABLATIONS])
    parser.add_argument("--train-samples", type=int, default=10000)
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--val-samples", type=int, default=10)
    parser.add_argument("--eval-samples", type=int, default=20)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--train-num-masks", type=int, default=4)
    parser.add_argument("--eval-num-masks", type=int, default=1)
    parser.add_argument("--train-mask-design", choices=("uniform_phase", "binary_j"), default="uniform_phase")
    parser.add_argument("--eval-mask-design", choices=("uniform_phase", "binary_j"), default="uniform_phase")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--learned-action-checkpoint",
        type=Path,
        default=None,
        help="Unrolled RAF checkpoint used as the learned update of the library (default: see learned_action).",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--weights-root",
        type=Path,
        default=None,
        help="Folder with <experiment>/controller.pt of the retrained experiments; they are then not trained.",
    )
    parser.add_argument("--include-near-field", action="store_true")
    parser.add_argument(
        "--near-field-only",
        action="store_true",
        help="Run only the evaluation of the main policy with the near-field model.",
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
    catalog = {x.name: x for x in ABLATIONS}
    unknown = sorted(set(args.experiments) - set(catalog))
    if unknown:
        raise SystemExit(f"Unknown experiments: {', '.join(unknown)}")
    if not args.dry_run:
        args.output_root.mkdir(parents=True, exist_ok=True)
        manifest = {
            "dataset": "FFHQ-256 validation",
            "training_mask": args.train_mask_design, "evaluation_mask": args.eval_mask_design,
            "training_snapshots": args.train_num_masks, "evaluation_snapshots": args.eval_num_masks,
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
                checkpoint: Path | None = trained_checkpoint(args, name)
                train_here = args.weights_root is None and not args.skip_training
                if train_here and not (args.skip_existing and checkpoint.exists()):
                    execute(train_cmd(args, item, folder), folder / "training.log", args.dry_run)
            elif item.controller_of:
                checkpoint = trained_checkpoint(args, item.controller_of)
            elif item.reference_checkpoint:
                checkpoint = Path(item.reference_checkpoint)
            else:
                checkpoint = None
            if checkpoint is not None and not args.dry_run and not (ROOT / checkpoint).exists() and not checkpoint.exists():
                raise SystemExit(f"{name}: controller not found at {checkpoint}")
            output = folder / "evaluation_600"
            if not (args.skip_existing and (output / "report.json").exists()):
                execute(eval_cmd(args, item, checkpoint, 600, output), folder / "evaluation_600.log", args.dry_run)

    if args.include_near_field or args.near_field_only:
        item = catalog["A0_full_B12_reference"]
        checkpoint = Path(item.reference_checkpoint or "")
        for distance_mm in NEAR_FIELD_DISTANCES_MM:
            label = f"z{distance_mm:g}mm".replace(".", "p")
            output = args.output_root / "near_field" / label
            if args.skip_existing and (output / "report.json").exists():
                continue
            command = eval_cmd(args, item, checkpoint, 600, output, runner=NEAR_FIELD_RUNNER)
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
