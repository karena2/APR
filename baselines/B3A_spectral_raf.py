from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines._paired_baseline_common import main_b3_raf as main  # noqa: E402


def _has_option(argv: list[str], *names: str) -> bool:
    return any(arg == name or arg.startswith(f"{name}=") for arg in argv for name in names)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if not _has_option(argv, "--init"):
        sys.argv.extend(["--init", "truncated_spectral"])
    if not _has_option(argv, "--max-iters"):
        sys.argv.extend(["--max-iters", "0"])
    if not _has_option(argv, "--save-dir"):
        sys.argv.extend(["--save-dir", "./runs/baselines/B3A_spectral_raf"])
    main()
