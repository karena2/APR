from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import Agent.runner as agent_runner  # noqa: E402
from ablations.code.near_field_operator import NearFieldCDPOperator  # noqa: E402


def parse_near_field_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--near-field-wavelength-m", type=float, default=670e-9)
    parser.add_argument("--near-field-pixel-pitch-m", type=float, default=6.5e-6)
    parser.add_argument("--near-field-distance-m", type=float, required=True)
    return parser.parse_known_args(argv)


def main() -> None:
    near, runner_args = parse_near_field_args(sys.argv[1:])

    def make_near_field_operator(
        image_size: int,
        num_masks: int,
        seed: int,
        dtype: torch.dtype,
        cdtype: torch.dtype,
        device: torch.device,
        mask_design: str,
    ):
        generator = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
        generator.manual_seed(int(seed))
        if mask_design != "uniform_phase":
            raise ValueError("The portable near-field evaluation currently supports uniform_phase masks only.")
        masks = torch.empty(
            (num_masks, image_size, image_size), dtype=dtype, device=device
        ).uniform_(-math.pi, math.pi, generator=generator)
        operator = NearFieldCDPOperator(
            masks=masks,
            dtype=dtype,
            cdtype=cdtype,
            device=device,
            wavelength_m=near.near_field_wavelength_m,
            pixel_pitch_m=near.near_field_pixel_pitch_m,
            distance_m=near.near_field_distance_m,
        )
        return operator, masks

    agent_runner.make_operator = make_near_field_operator
    sys.argv = [sys.argv[0], *runner_args]
    agent_runner.main()
    if "--save-dir" in runner_args:
        save_dir = Path(runner_args[runner_args.index("--save-dir") + 1])
        report_path = save_dir / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["forward_model"] = {
            "name": "coded_fresnel_transfer",
            "wavelength_m": near.near_field_wavelength_m,
            "pixel_pitch_m": near.near_field_pixel_pitch_m,
            "distance_m": near.near_field_distance_m,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
