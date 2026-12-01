"""RPI-style library template and controller-head expansion.

Randomized probe imaging (RPI; Levitan et al., 2020) reconstructs the object by
minimizing the amplitude loss with Adam. The per-component step normalization of
Adam compensates the strongly non-uniform illumination of a speckled probe (on
CXIDB-175, A^H A 1 spans 0.1-2.3 over the aperture), which the single global step
of the amplitude-flow template cannot. This module adds one RPI iteration as an
APR library action, solver "rpi_adam":

    g = grad f_g(x);   m <- b1 m + (1 - b1) g;   v <- b2 v + (1 - b2) g*g (real and imaginary parts)
    x <- Proj( x - eta * m_hat / (sqrt(v_hat) + eps) ),

with eta the policy's step-size control. The moments live in the solver state: they
persist while the policy keeps selecting this template and are reset when it
switches, like the auxiliary variables of the other templates.

Adding a template enlarges the policy's solver head. `load_controller_weights`
loads a checkpoint trained with a smaller library and initializes each new head row
as a copy of an existing template's row (amplitude flow by default), so that the
extended policy starts from the behavior of the trained one.
"""
from __future__ import annotations

from pathlib import Path

import torch

import blocks.solvers.common as solvers_common
from blocks.solvers.base import SOLVER_REGISTRY, Solver
from core.state import SolverState

RPI_TEMPLATE = "rpi_adam"
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
# Learning rate = STEP_SCALE * the policy's step control. Right after a reset (every template
# switch, Eq. 7), an Adam update moves every pixel by about the learning rate, so the policy's
# step range [1e-4, 1] is far too large for this template on objects with |x| <= 1 (it caused the
# collapsed test frames). Agents set STEP_SCALE (e.g. 0.03, the tuned RPI learning rate) and store
# it in the checkpoint; baselines keep 1.0 and tune the learning rate directly.
STEP_SCALE = 1.0


def set_step_scale(scale: float) -> None:
    global STEP_SCALE
    STEP_SCALE = float(scale)


@SOLVER_REGISTRY.register(RPI_TEMPLATE)
class RPIAdamSolver(Solver):
    name = RPI_TEMPLATE

    def initialize(self, x0, y, operator, likelihood, prior, cfg) -> SolverState:
        del operator, likelihood, prior, cfg
        return SolverState(x=x0, x0=x0, y=y)

    def step(self, state: SolverState, operator, likelihood, cfg) -> SolverState:
        project = solvers_common.project_unit_modulus  # resolved at call time (patched for real data)
        b1, b2 = ADAM_BETAS
        grad = likelihood.gradient(state.x, state.y, operator, cfg)
        g = torch.view_as_real(grad)
        meta = state.metadata
        m = meta.get("rpi_adam_m")
        v = meta.get("rpi_adam_v")
        t = int(meta.get("rpi_adam_t", 0)) + 1
        m = (1 - b1) * g if m is None else b1 * m + (1 - b1) * g
        v = (1 - b2) * g.square() if v is None else b2 * v + (1 - b2) * g.square()
        m_hat = m / (1 - b1**t)
        v_hat = v / (1 - b2**t)
        update = torch.view_as_complex((m_hat / (v_hat.sqrt() + ADAM_EPS)).contiguous())
        state.x = project(state.x - STEP_SCALE * float(cfg.step_size) * update, float(cfg.eps))
        meta["rpi_adam_m"], meta["rpi_adam_v"], meta["rpi_adam_t"] = m, v, t
        state.iteration += 1
        return state


def load_controller_weights(controller, checkpoint: Path, device, init_new_from: str = "amplitude_flow") -> dict:
    """Load a controller checkpoint, expanding the solver head if the library was extended.

    Returns the checkpoint metadata. Heads for likelihoods and priors must match exactly.
    """
    payload = torch.load(checkpoint, map_location=device)
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    state = payload.get("controller_state_dict", payload)
    saved_solvers = list(metadata.get("solver_portfolio", controller.solver_names))
    current = controller.state_dict()
    new_state = {}
    for key, value in state.items():
        target = current[key]
        if value.shape == target.shape:
            new_state[key] = value
            continue
        if not key.endswith(("head_solver.weight", "head_solver.bias")):
            raise ValueError(f"Incompatible parameter {key}: {tuple(value.shape)} vs {tuple(target.shape)}")
        expanded = target.clone()
        for row, name in enumerate(controller.solver_names):
            source = name if name in saved_solvers else init_new_from
            expanded[row] = value[saved_solvers.index(source)]
        new_state[key] = expanded
    controller.load_state_dict(new_state)
    added = [n for n in controller.solver_names if n not in saved_solvers]
    if added:
        print(f"[real_data_rpi_template] solver head expanded with {added} (initialized from {init_new_from})", flush=True)
    return metadata
