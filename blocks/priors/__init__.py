from .base import PRIOR_REGISTRY, Prior

DEFAULT_PRIOR_PORTFOLIO = [
    "difffpr",
    "drunet_legacy",
    "tv_legacy",
]

PRIOR_CHOICES = ["none", *DEFAULT_PRIOR_PORTFOLIO]

__all__ = [
    "DEFAULT_PRIOR_PORTFOLIO",
    "PRIOR_CHOICES",
    "PRIOR_REGISTRY",
    "Prior",
]

from . import difffpr as _difffpr  # noqa: E402,F401
from . import drunet_legacy as _drunet_legacy  # noqa: E402,F401
from . import identity as _identity  # noqa: E402,F401
from . import tv_legacy as _tv_legacy  # noqa: E402,F401
