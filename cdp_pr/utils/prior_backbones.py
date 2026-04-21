from __future__ import annotations

import torch

from cdp_pr.utils.deepinv_compat import ensure_local_deepinv_importable


def resolve_model_device(device_name: str) -> torch.device:
    return torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")


def normalize_optional_path(value: str) -> str | None:
    text = str(value).strip()
    return None if text.lower() in {"", "none", "null"} else text


def import_deepinv_symbol(module_path: str, symbol_name: str):
    ensure_local_deepinv_importable()
    last_exc = None
    for _ in range(2):
        try:
            module = __import__(module_path, fromlist=[symbol_name])
            return getattr(module, symbol_name)
        except Exception as exc:  # pragma: no cover
            last_exc = exc
    if last_exc is None:  # pragma: no cover
        raise RuntimeError(f"Unknown error importing {symbol_name} from {module_path}.")
    raise last_exc
