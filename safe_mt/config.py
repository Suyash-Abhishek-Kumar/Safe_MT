"""Load the TOML configuration in ``configs/``."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.toml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read a TOML config file. Falls back to ``configs/default.toml``."""
    p = Path(path) if path else DEFAULT_CONFIG
    if not p.exists():
        return {}
    with p.open("rb") as fh:
        return tomllib.load(fh)
