from __future__ import annotations

from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class ComponentRegistry(Generic[T]):
    def __init__(self, name: str):
        self.name = name
        self._builders: dict[str, Callable[..., T]] = {}

    def register(self, key: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        normalized = key.strip().lower()

        def decorator(builder: Callable[..., T]) -> Callable[..., T]:
            if normalized in self._builders:
                raise ValueError(f"{self.name} '{normalized}' is already registered.")
            self._builders[normalized] = builder
            return builder

        return decorator

    def build(self, key: str, *args, **kwargs) -> T:
        normalized = key.strip().lower()
        if normalized not in self._builders:
            available = ", ".join(sorted(self._builders))
            raise KeyError(f"Unknown {self.name} '{key}'. Available: {available}")
        return self._builders[normalized](*args, **kwargs)

    def keys(self) -> list[str]:
        return sorted(self._builders)
