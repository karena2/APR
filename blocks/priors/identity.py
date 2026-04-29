from __future__ import annotations

from blocks.priors.base import PRIOR_REGISTRY, Prior
from config.schema import CDPConfig


@PRIOR_REGISTRY.register("none")
class IdentityPrior(Prior):
    name = "none"

    def apply(self, x, cfg: CDPConfig):
        del cfg
        return x
