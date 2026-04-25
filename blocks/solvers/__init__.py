from .base import SOLVER_REGISTRY, Solver

DEFAULT_SOLVER_PORTFOLIO = [
    "ap",
    "raar",
    "hio",
    "wirtinger_flow",
    "amplitude_flow",
    "admm",
    "phasemax",
]

SOLVER_CHOICES = [
    *DEFAULT_SOLVER_PORTFOLIO,
    "convex",
    "pnp_admm",
]

__all__ = ["DEFAULT_SOLVER_PORTFOLIO", "SOLVER_CHOICES", "SOLVER_REGISTRY", "Solver"]

from . import admm as _admm  # noqa: E402,F401
from . import amplitude_flow as _amplitude_flow  # noqa: E402,F401
from . import ap as _ap  # noqa: E402,F401
from . import hio as _hio  # noqa: E402,F401
from . import phasemax as _phasemax  # noqa: E402,F401
from . import raar as _raar  # noqa: E402,F401
from . import wirtinger_flow as _wirtinger_flow  # noqa: E402,F401
