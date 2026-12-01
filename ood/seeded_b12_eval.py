#!/usr/bin/env python3
"""Seed and invoke the unchanged B12 evaluation entry point."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
B12_SCRIPT = PROJECT_ROOT / "baselines" / "B12_agentic_selector.py"


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--action-seed", type=int, required=True)
    known, remaining = parser.parse_known_args()

    torch.manual_seed(int(known.action_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(known.action_seed))

    sys.argv = [B12_SCRIPT.as_posix(), *remaining]
    runpy.run_path(B12_SCRIPT.as_posix(), run_name="__main__")


if __name__ == "__main__":
    main()
