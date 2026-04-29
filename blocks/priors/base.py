from __future__ import annotations

from abc import ABC, abstractmethod

from config.schema import CDPConfig
from core.registry import ComponentRegistry


class Prior(ABC):
    name = "base"

    def prepare(self, cfg: CDPConfig) -> None:
        del cfg

    @abstractmethod
    def apply(self, x, cfg: CDPConfig):
        raise NotImplementedError


PRIOR_REGISTRY: ComponentRegistry[Prior] = ComponentRegistry("prior")
