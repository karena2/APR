from .base import LIKELIHOOD_REGISTRY, Likelihood

DEFAULT_LIKELIHOOD_PORTFOLIO = [
    "amplitude",
    "phasemax",
    "robust",
    "gaussian",
    "poisson_gaussian",
]

LIKELIHOOD_CHOICES = [*DEFAULT_LIKELIHOOD_PORTFOLIO]

__all__ = [
    "DEFAULT_LIKELIHOOD_PORTFOLIO",
    "LIKELIHOOD_CHOICES",
    "LIKELIHOOD_REGISTRY",
    "Likelihood",
]

from . import amplitude as _amplitude  # noqa: E402,F401
from . import gaussian as _gaussian  # noqa: E402,F401
from . import poisson as _poisson  # noqa: E402,F401
from . import poisson_gaussian as _poisson_gaussian  # noqa: E402,F401
from . import phasemax as _phasemax  # noqa: E402,F401
from . import robust as _robust  # noqa: E402,F401
