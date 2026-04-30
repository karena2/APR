from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines.B1_null_ap import main  # noqa: E402


def _has_option(argv: list[str], *names: str) -> bool:
    return any(arg == name or arg.startswith(f"{name}=") for arg in argv for name in names)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if not _has_option(argv, "--init"):
        sys.argv.extend(["--init", "truncated_spectral"])
    if not _has_option(argv, "--max-iters"):
        sys.argv.extend(["--max-iters", "1000"])
    if not _has_option(argv, "--init-truncated-spectral-alpha"):
        sys.argv.extend(["--init-truncated-spectral-alpha", "1.0"])
    if not _has_option(argv, "--init-truncated-kernel-size"):
        sys.argv.extend(["--init-truncated-kernel-size", "5"])
    if not _has_option(argv, "--init-truncated-sigma"):
        sys.argv.extend(["--init-truncated-sigma", "1.25"])
    if not _has_option(argv, "--save-dir"):
        sys.argv.extend(["--save-dir", "./runs/baselines/B1B_spectral_ap"])
    main()
