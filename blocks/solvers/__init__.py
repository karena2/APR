from .base import SOLVER_REGISTRY, Solver

DEFAULT_SOLVER_PORTFOLIO = [
    "pap",
    "wirtinger_flow",
    "amplitude_flow",
    "admm",
    "phasemax_convex",
    "raar",
    "unrolled_raf",
    "on_red",
]

SOLVER_CHOICES = ["ap", *DEFAULT_SOLVER_PORTFOLIO]

__all__ = ["DEFAULT_SOLVER_PORTFOLIO", "SOLVER_CHOICES", "SOLVER_REGISTRY", "Solver"]

from . import ap as _ap  # noqa: E402,F401
from . import admm as _admm  # noqa: E402,F401
from . import amplitude_flow as _amplitude_flow  # noqa: E402,F401
from . import phasemax_convex as _phasemax_convex  # noqa: E402,F401
from . import raar as _raar  # noqa: E402,F401
from . import on_red as _on_red  # noqa: E402,F401
from . import wirtinger_flow as _wirtinger_flow  # noqa: E402,F401
