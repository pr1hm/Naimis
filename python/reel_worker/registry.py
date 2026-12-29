from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any


def load_model_registry(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    with p.open("rb") as f:
        return tomllib.load(f)
