from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class SolverState:
    x: torch.Tensor
    y: torch.Tensor
    iteration: int = 0
    x0: torch.Tensor | None = None
    z: torch.Tensor | None = None
    dual: torch.Tensor | None = None
    history: dict[str, list[float]] = field(default_factory=lambda: {"iter": [], "loss": []})
    metadata: dict[str, Any] = field(default_factory=dict)

    def record(self, loss: float | None = None, **scalars: float) -> None:
        self.history.setdefault("iter", []).append(int(self.iteration))
        if loss is not None:
            self.history.setdefault("loss", []).append(float(loss))
        for key, value in scalars.items():
            self.history.setdefault(key, []).append(float(value))
