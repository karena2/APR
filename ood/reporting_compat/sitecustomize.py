"""Python 3.14 compatibility for reporting summaries containing failed samples.

This module is loaded by Python's standard ``site`` initialization only for the
OOD subprocesses. It does not modify tensors, controller actions, solvers, or
per-sample metrics. A non-finite per-sample metric remains non-finite and is
counted as a failure by ``ood/summarize_ood.py``.
"""

from __future__ import annotations

import math
import statistics


_original_pstdev = statistics.pstdev


def _finite_pstdev(data, mu=None):
    values = list(data)
    finite = [value for value in values if math.isfinite(float(value))]
    if len(finite) < 2:
        return 0.0
    finite_mu = mu if mu is not None and math.isfinite(float(mu)) else None
    return _original_pstdev(finite, finite_mu)


statistics.pstdev = _finite_pstdev
