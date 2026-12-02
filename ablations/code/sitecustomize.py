"""Optional process-wide near-field overlay for portable baseline evaluation."""

from __future__ import annotations

import os
import sys
from pathlib import Path


if os.environ.get("AGENTIC_NEAR_FIELD", "0") == "1":
    repository_root = Path(__file__).resolve().parents[2]
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))
    import core.operator_cdp as operator_module
    from near_field_operator import NearFieldCDPOperator

    operator_module.CDPOperator = NearFieldCDPOperator
