"""Dataset discovery, fingerprinting, and safe loading."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import get_project_root, load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def file_fingerprint(path: Path) -> str:
    """Full, streaming SHA-256 for dataset versioning."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def locate_dataset_file(filename: str, raw_dir: str | Path = "data/raw") -> Path | None:
    """Find ``filename`` in data/raw/ first, then repository root."""
    candidates = [
        resolve_path(raw_dir) / filename,
        get_project_root() / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def discover_datasets(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Inspect all expected dataset files without assuming missing ones exist."""
    cfg = cfg or load_config()
    raw_dir = cfg["paths"]["raw_dir"]
    dataset_names: dict[str, str] = cfg["datasets"]

    files_info: dict[str, dict[str, Any]] = {}
    for key, filename in dataset_names.items():
        path = locate_dataset_file(filename, raw_dir)
        if path is not None:
            size_bytes = path.stat().st_size
            files_info[key] = {
                "filename": filename,
                "exists": True,
                "path": str(path.relative_to(get_project_root())) if path.is_relative_to(get_project_root()) else path.name,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 3),
                "fingerprint": file_fingerprint(path),
            }
        else:
            files_info[key] = {
                "filename": filename,
                "exists": False,
                "path": None,
                "size_bytes": 0,
                "size_mb": 0.0,
                "fingerprint": None,
            }

    has_metadata = files_info["tmdb_metadata"]["exists"]
    has_credits = files_info["tmdb_credits"]["exists"]
    has_keywords = files_info["tmdb_keywords"]["exists"]
    has_links = files_info["links_small"]["exists"] or files_info["links_full"]["exists"]
    has_ratings = files_info["ratings_small"]["exists"] or files_info["ratings_full"]["exists"]
    has_movielens = files_info["movielens_movies"]["exists"]

    if has_metadata and has_credits and has_links and has_ratings and has_keywords:
        mode = "full_kaggle"
    elif has_metadata and has_credits:
        mode = "partial_kaggle"
    elif has_movielens or has_credits:
        mode = "available_only"
    else:
        mode = "no_data"

    missing_optional_or_essential = [
        info["filename"]
        for k, info in files_info.items()
        if not info["exists"] and k in ("tmdb_metadata", "tmdb_keywords", "links_small", "ratings_small")
    ]

    return {
        "mode": mode,
        "has_movielens": has_movielens,
        "has_metadata": has_metadata,
        "has_credits": has_credits,
        "has_keywords": has_keywords,
        "has_links": has_links,
        "has_ratings": has_ratings,
        "missing_kaggle_files": missing_optional_or_essential,
        "files": files_info,
    }


def load_movielens_movies(path: str | Path | None = None) -> pd.DataFrame:
    """Load MovieLens ``movies.csv`` (movieId, title, genres)."""
    cfg = load_config()
    resolved = Path(path) if path else locate_dataset_file(cfg["datasets"]["movielens_movies"], cfg["paths"]["raw_dir"])
    if resolved is None or not resolved.is_file():
        raise FileNotFoundError("movies.csv not found in data/raw/ or repository root.")
    logger.info("Loading MovieLens movies from %s", resolved)
    df = pd.read_csv(resolved, dtype={"movieId": "string", "title": "string", "genres": "string"})
    return df


def load_tmdb_credits(path: str | Path | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Load TMDB ``credits.csv`` (cast, crew, id)."""
    cfg = load_config()
    resolved = Path(path) if path else locate_dataset_file(cfg["datasets"]["tmdb_credits"], cfg["paths"]["raw_dir"])
    if resolved is None or not resolved.is_file():
        raise FileNotFoundError("credits.csv not found in data/raw/ or repository root.")
    logger.info("Loading TMDB credits from %s (nrows=%s)", resolved, nrows)
    df = pd.read_csv(resolved, nrows=nrows, dtype={"cast": "string", "crew": "string", "id": "string"})
    return df


def load_optional_csv(key: str, cfg: dict[str, Any] | None = None, **kwargs: Any) -> pd.DataFrame | None:
    """Load an optional Kaggle CSV if present, else return None."""
    cfg = cfg or load_config()
    filename = cfg["datasets"].get(key)
    if not filename:
        return None
    resolved = locate_dataset_file(filename, cfg["paths"]["raw_dir"])
    if resolved is None:
        return None
    logger.info("Loading optional dataset %s from %s", key, resolved)
    return pd.read_csv(resolved, **kwargs)
