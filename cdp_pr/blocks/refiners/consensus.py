from __future__ import annotations

import torch

from cdp_pr.blocks.refiners.base import REFINER_REGISTRY, Refiner
from cdp_pr.config.schema import CDPConfig
from cdp_pr.core.operator_cdp import CDPOperator
from cdp_pr.core.state import SolverState


@REFINER_REGISTRY.register("consensus")
class ConsensusRefiner(Refiner):
    name = "consensus"

    def run(self, state: SolverState, y, operator: CDPOperator, prior, cfg: CDPConfig):
        del y
        candidates = [state.x]
        weights = [1.0]

        if state.z is not None:
            candidates.append(state.z)
            weights.append(float(cfg.consensus_weight_z))

        field = state.metadata.get("field")
        field_dual = state.metadata.get("field_dual")
        if field is not None:
            field_term = field if field_dual is None else field - field_dual
            candidates.append(operator.field_adjoint(field_term))
            weights.append(float(cfg.consensus_weight_field))

        x = sum(weight * cand for weight, cand in zip(weights, candidates)) / max(sum(weights), 1e-8)
        if prior.name != "none":
            x = prior.apply(x, cfg)
        return x
