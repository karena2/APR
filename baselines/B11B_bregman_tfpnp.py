from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines.B11A_tfpnp import main  # noqa: E402


def _has_option(argv: list[str], *names: str) -> bool:
    return any(arg == name or arg.startswith(f"{name}=") for arg in argv for name in names)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if not _has_option(argv, "--init"):
        sys.argv.extend(["--init", "bregman_spectral"])
    if not _has_option(argv, "--init-bregman-divergence"):
        sys.argv.extend(["--init-bregman-divergence", "l2"])
    if not _has_option(argv, "--init-bregman-tail"):
        sys.argv.extend(["--init-bregman-tail", "upper"])
    if not _has_option(argv, "--init-bregman-keep-frac"):
        sys.argv.extend(["--init-bregman-keep-frac", "0.5"])
    if not _has_option(argv, "--denoiser"):
        sys.argv.extend(["--denoiser", "identity"])
    if not _has_option(argv, "--max-episode-steps"):
        sys.argv.extend(["--max-episode-steps", "1"])
    if not _has_option(argv, "--action-pack"):
        sys.argv.extend(["--action-pack", "1"])
    if not _has_option(argv, "--save-dir"):
        sys.argv.extend(["--save-dir", "./runs/baselines/B11B_bregman_tfpnp"])
    main()
