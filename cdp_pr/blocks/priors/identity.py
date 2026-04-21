from __future__ import annotations

from cdp_pr.blocks.priors.base import PRIOR_REGISTRY, Prior
from cdp_pr.config.schema import CDPConfig


@PRIOR_REGISTRY.register("none")
class IdentityPrior(Prior):
    name = "none"

    def apply(self, x, cfg: CDPConfig):
        del cfg
        return x
