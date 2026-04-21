from __future__ import annotations

from dataclasses import asdict

from .schema import CDPConfig


def default_config() -> CDPConfig:
    return CDPConfig()


def default_config_dict() -> dict[str, object]:
    return asdict(default_config())
