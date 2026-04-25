from .base import INITIALIZER_REGISTRY, Initializer

DEFAULT_INITIALIZER_PORTFOLIO = [
    "truncated_spectral",
    "bregman_spectral",
    "null_init",
    "orthogonality_promoting",
]

INITIALIZER_CHOICES = [
    "truncated_spectral",
    "bregman_spectral",
    "learned_spectral",
    "null_init",
    "orthogonality_promoting",
    "robust_spectral",
]

__all__ = [
    "DEFAULT_INITIALIZER_PORTFOLIO",
    "INITIALIZER_CHOICES",
    "INITIALIZER_REGISTRY",
    "Initializer",
]

from . import bregman_spectral as _bregman_spectral  # noqa: E402,F401
from . import learned_spectral as _learned_spectral  # noqa: E402,F401
from . import null as _null  # noqa: E402,F401
from . import orthogonality_promoting as _orthogonality_promoting  # noqa: E402,F401
from . import robust_spectral as _robust_spectral  # noqa: E402,F401
from . import truncated_spectral as _truncated_spectral  # noqa: E402,F401
