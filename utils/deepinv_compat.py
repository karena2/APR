from __future__ import annotations

import importlib.metadata as importlib_metadata


def ensure_local_deepinv_importable() -> None:
    if getattr(ensure_local_deepinv_importable, "_patched", False):
        return
    try:
        importlib_metadata.metadata("deepinv")
        return
    except importlib_metadata.PackageNotFoundError:
        original_metadata = importlib_metadata.metadata

        def _patched_metadata(name: str):
            if name == "deepinv":
                return {
                    "Name": "deepinv",
                    "Summary": "Vendored deepinv package",
                    "Version": "0.0-local",
                    "Author": "local",
                    "Project-URL": "https://github.com/deepinv/deepinv",
                    "License": "BSD-3-Clause",
                }
            return original_metadata(name)

        importlib_metadata.metadata = _patched_metadata
        ensure_local_deepinv_importable._patched = True
