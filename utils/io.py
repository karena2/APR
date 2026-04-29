from __future__ import annotations

import json
from pathlib import Path


def ensure_parent_dir(path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def write_json(data: dict, path: str | Path) -> None:
    output_path = ensure_parent_dir(path)
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
