from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines.unrolled_common import HIONetStyleAPNet, run_fixed_operator_baseline  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "B10 HIONet-style learned unrolling baseline: unfolded alternating projections "
            "with a learned object-domain proximal projection."
        )
    )
    parser.add_argument("--data-dir", type=str, default="data/ffhq256")
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation", "all"])
    parser.add_argument("--train-split", type=str, default="train", choices=["train", "validation", "all"])
    parser.add_argument("--save-dir", type=str, default="./runs/baselines/B10A_hionet_ap")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-masks", type=int, default=4)
    parser.add_argument("--mask-design", type=str, default="uniform_phase", choices=["gaussian", "uniform_phase", "binary_j"])
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=10000, help="Use all train images when set to 0.")
    parser.add_argument("--train-start-index", type=int, default=0)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--train-epochs", type=int, default=20)
    parser.add_argument("--train-lr", type=float, default=1e-3)
    parser.add_argument("--train-weight-decay", type=float, default=1e-5)
    parser.add_argument("--train-data-weight", type=float, default=0.02)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--unrolled-denoiser", type=str, default="small", choices=["drunet", "small", "none"])
    parser.add_argument("--drunet-pretrained", type=str, default="download")
    parser.add_argument("--drunet-sigma", type=float, default=0.02)
    parser.add_argument("--drunet-domain", type=str, default="phase", choices=["phase", "cossin"])
    parser.add_argument("--drunet-max-batch", type=int, default=96)
    parser.add_argument("--init-step-size", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--snr-db", type=float, default=30.0)
    parser.add_argument("--init", type=str, default="truncated_spectral", choices=["truncated_spectral", "bregman_spectral"])
    parser.add_argument("--init-power-iters", type=int, default=100)
    parser.add_argument("--init-bregman-divergence", type=str, default="l2", choices=["kl", "poisson", "itakura_saito", "l2"])
    parser.add_argument("--init-bregman-tail", type=str, default="upper", choices=["upper", "lower", "two_sided"])
    parser.add_argument("--init-bregman-keep-frac", type=float, default=0.5)
    parser.add_argument("--init-bregman-clip-quantile", type=float, default=1.0)
    parser.add_argument("--init-truncated-spectral-alpha", type=float, default=1.0)
    parser.add_argument("--init-truncated-kernel-size", type=int, default=5)
    parser.add_argument("--init-truncated-sigma", type=float, default=1.25)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--save-figures", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-reconstructions", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.init == "bregman_spectral":
        baseline_id = "B10.B"
        baseline_name = "bregman_hionet_ap"
        description = "Bregman-initialized HIONet-style unfolded alternating-projection baseline for noisy CDP phase retrieval."
        title_prefix = "B10B Bregman HIONet-style AP"
    else:
        baseline_id = "B10.A"
        baseline_name = "hionet_ap"
        description = "HIONet-style unfolded alternating-projection baseline for noisy CDP phase retrieval."
        title_prefix = "B10A HIONet-style AP"

    if args.unrolled_denoiser == "small":
        prior_label = "learned_small_proximal"
    elif args.unrolled_denoiser == "drunet":
        prior_label = "frozen_pretrained_drunet"
    else:
        prior_label = "none"

    def model_factory(parsed_args):
        return HIONetStyleAPNet(
            image_size=parsed_args.image_size,
            num_layers=parsed_args.num_layers,
            init_beta=0.8,
            channels=parsed_args.hidden_channels,
            denoiser_kind=parsed_args.unrolled_denoiser,
            drunet_pretrained=parsed_args.drunet_pretrained,
            drunet_sigma=parsed_args.drunet_sigma,
            drunet_domain=parsed_args.drunet_domain,
            drunet_max_batch=parsed_args.drunet_max_batch,
        )

    run_fixed_operator_baseline(
        args,
        model_factory=model_factory,
        report_fields={
            "baseline_id": baseline_id,
            "baseline_name": baseline_name,
            "description": description,
            "pipeline": {
                "init": args.init,
                "solver": "unrolled_alternating_projection",
                "prior": prior_label,
                "paper_alignment": (
                    "Follows HIONet's unfolded projection principle: each layer applies Fourier-domain "
                    "amplitude consistency followed by a selectable object-domain proximal correction."
                ),
            },
        },
        title_prefix=title_prefix,
        solver="hionet_ap",
    )


if __name__ == "__main__":
    main()
