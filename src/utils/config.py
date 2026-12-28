"""Central configuration management, path resolution, and reproducibility helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def get_project_root() -> Path:
    """Return the absolute path to the repository root directory."""
    env_root = os.environ.get("CINEMATCH_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from config/config.yaml (or a provided path)."""
    root = get_project_root()
    if config_path is None:
        env_path = os.environ.get("CINEMATCH_CONFIG_PATH")
        path = Path(env_path) if env_path else root / "config" / "config.yaml"
    else:
        path = Path(config_path)
    if not path.is_absolute():
        path = root / path
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (get_project_root() / p).resolve()


def ensure_dirs(cfg: dict[str, Any] | None = None) -> None:
    """Create all configured output directories if missing."""
    cfg = cfg or load_config()
    for rel_path in cfg.get("paths", {}).values():
        resolve_path(rel_path).mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic seeds for Python random and NumPy."""
    random.seed(seed)
    np.random.seed(seed)
