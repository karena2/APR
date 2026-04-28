from .base import PRIOR_REGISTRY, Prior

DEFAULT_PRIOR_PORTFOLIO = [
    "difffpr",
    "drunet_legacy",
    "structure_tensor_harris_legacy",
    "tv_legacy",
    "diffusion",
    "latent_generator",
]

PRIOR_CHOICES = ["none", *DEFAULT_PRIOR_PORTFOLIO]

__all__ = [
    "DEFAULT_PRIOR_PORTFOLIO",
    "PRIOR_CHOICES",
    "PRIOR_REGISTRY",
    "Prior",
]

from . import diffusion_adapter as _diffusion  # noqa: E402,F401
from . import difffpr as _difffpr  # noqa: E402,F401
from . import drunet_legacy as _drunet_legacy  # noqa: E402,F401
from . import identity as _identity  # noqa: E402,F401
from . import latent_generator_adapter as _latent_generator  # noqa: E402,F401
from . import structure_tensor_harris_legacy as _structure_tensor_harris_legacy  # noqa: E402,F401
from . import tv_legacy as _tv_legacy  # noqa: E402,F401
