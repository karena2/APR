from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Agent.runner import main  # noqa: E402


# Main run mode switches. Edit these first.
TRAIN_AGENT = True
TRAIN_FROM_CHECKPOINT = False


B12_DEFAULT_ARGS = [
    # Data/evaluation defaults. Explicit CLI values, including Baseline_final.py
    # values, are appended after these and therefore override them.
    "--data-dir",
    "data/ffhq256",
    "--split",
    "validation",
    "--train-split",
    "train",
    "--save-dir",
    "runs/baselines/B12_agentic_selector",
    "--image-size",
    "256",
    "--num-masks",
    "4",
    "--mask-design",
    "uniform_phase",
    "--max-samples",
    "10",
    "--max-train-samples",
    "10000",
    "--train-batch-size",
    "128",
    "--train-epochs",
    "30",
    "--val-every",
    "1",
    "--val-samples",
    "10",
    "--device",
    "cuda",
    "--precision",
    "32",
    "--snr-db",
    "30",
    "--seed",
    "0",
    # One agent action is one reconstruction iteration with the selected block.
    "--max-iters",
    "24",
    "--init",
    "truncated_spectral",
    "--init-power-iters",
    "100",
    "--init-project",
    "--init-truncated-spectral-alpha",
    "1.0",
    "--init-truncated-kernel-size",
    "5",
    "--init-truncated-sigma",
    "1.25",
    "--init-bregman-divergence",
    "kl",
    "--init-bregman-tail",
    "upper",
    "--init-bregman-keep-frac",
    "0.25",
    # Agent action space.
    "--solver-portfolio",
    "raar",
    "admm",
    "amplitude_flow",
    "unrolled_raf",
    "--likelihood-portfolio",
    "robust",
    "amplitude",
    "--prior-portfolio",
    "none",
    "drunet_legacy",
    "tv_legacy",
    # Learned one-step unrolled solver action.
    "--learned-action-checkpoint",
    "runs/baselines/B8A_unrolled_raf/checkpoint.pt",
    "--learned-action-layers",
    "12",
    "--learned-action-channels",
    "32",
    "--learned-action-denoiser",
    "small",
    "--learned-action-drunet-pretrained",
    "download",
    "--learned-action-drunet-sigma",
    "0.02",
    "--learned-action-drunet-domain",
    "phase",
    "--learned-action-drunet-max-batch",
    "96",
    # Continuous action ranges and physics/prior parameters.
    "--step-size",
    "0.01",
    "--step-size-min",
    "0.0001",
    "--step-size-max",
    "1.0",
    "--admm-rho",
    "3.5",
    "--rho-min",
    "0.01",
    "--rho-max",
    "5.0",
    "--raar-beta",
    "0.55",
    "--raar-beta-min",
    "0.35",
    "--raar-beta-max",
    "0.75",
    "--prior-strength",
    "0.0",
    "--prior-strength-min",
    "0.0",
    "--prior-strength-max",
    "0.02",
    "--prior-every",
    "1",
    "--prior-domain",
    "phase",
    "--deep-prior-pretrained",
    "download",
    "--robust-loss",
    "huber",
    "--robust-delta",
    "0.02",
    "--gaussian-noise-var",
    "1.0",
    "--gaussian-prox-iters",
    "8",
    "--online-batch-frac",
    "0.5",
    # PPO/RL training.
    "--reward-type",
    "psnr",
    "--rl-iter-cost",
    "0.0",
    "--rl-conv-coef",
    "0.0",
    "--rl-terminal-weight",
    "0.1",
    "--rl-discount",
    "0.95",
    "--rl-entropy-beta",
    "0.003",
    "--rl-value-coef",
    "0.5",
    "--rl-gae-lambda",
    "0.95",
    "--rl-ppo-clip",
    "0.2",
    "--rl-ppo-epochs",
    "4",
    "--rl-ppo-minibatch-size",
    "256",
    "--rl-max-grad-norm",
    "0.5",
    "--rl-target-kl",
    "0.03",
    "--hidden-dim",
    "128",
    "--train-lr",
    "3e-5",
]


def _has_cli_flag(args: list[str], *flags: str) -> bool:
    return any(arg == flag or arg.startswith(f"{flag}=") for arg in args for flag in flags)


def apply_b12_defaults() -> None:
    user_args = sys.argv[1:]
    mode_args: list[str] = []
    if not _has_cli_flag(user_args, "--eval-only", "--retrain"):
        if TRAIN_AGENT:
            if not TRAIN_FROM_CHECKPOINT and not _has_cli_flag(user_args, "--retrain"):
                mode_args.append("--retrain")
        else:
            mode_args.append("--eval-only")
    sys.argv = [sys.argv[0], *B12_DEFAULT_ARGS, *mode_args, *user_args]


if __name__ == "__main__":
    apply_b12_defaults()
    main()
