"""Dataset schema validation and ID-compatibility checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.loader import discover_datasets, load_movielens_movies, load_tmdb_credits
from src.utils.config import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

EXPECTED_MOVIELENS_COLS = {"movieId", "title", "genres"}
EXPECTED_CREDITS_COLS = {"cast", "crew", "id"}


def validate_movielens_movies(df: pd.DataFrame) -> dict[str, Any]:
    """Run integrity checks on MovieLens movies.csv."""
    missing_cols = sorted(EXPECTED_MOVIELENS_COLS - set(df.columns))
    if missing_cols:
        raise ValueError(f"movies.csv missing required columns: {missing_cols}")

    dup_ids = int(df["movieId"].duplicated().sum())
    dup_titles = int(df["title"].duplicated().sum())
    nulls = {k: int(v) for k, v in df.isnull().sum().to_dict().items()}
    no_genres = int((df["genres"].fillna("") == "(no genres listed)").sum())
    mem_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 3)

    return {
        "valid": True,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": df.columns.tolist(),
        "null_counts": nulls,
        "unique_movie_ids": int(df["movieId"].nunique()),
        "duplicate_movie_ids": dup_ids,
        "unique_titles": int(df["title"].nunique()),
        "duplicate_titles": dup_titles,
        "no_genres_listed_count": no_genres,
        "memory_mb": mem_mb,
    }


def validate_tmdb_credits(df: pd.DataFrame) -> dict[str, Any]:
    """Run integrity checks on TMDB credits.csv."""
    missing_cols = sorted(EXPECTED_CREDITS_COLS - set(df.columns))
    if missing_cols:
        raise ValueError(f"credits.csv missing required columns: {missing_cols}")

    numeric_ids = pd.to_numeric(df["id"], errors="coerce")
    invalid_ids = int(numeric_ids.isna().sum())
    valid_ids = numeric_ids.dropna().astype("int64")
    dup_id_rows = int(valid_ids.duplicated().sum())
    empty_cast = int(df["cast"].fillna("[]").str.strip().isin(["[]", ""]).sum())
    empty_crew = int(df["crew"].fillna("[]").str.strip().isin(["[]", ""]).sum())
    mem_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 3)

    return {
        "valid": True,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "columns": df.columns.tolist(),
        "invalid_non_numeric_ids": invalid_ids,
        "unique_tmdb_ids": int(valid_ids.nunique()),
        "null_counts": {k: int(v) for k, v in df.isna().sum().items()},
        "duplicate_id_extra_rows": dup_id_rows,
        "empty_cast_rows": empty_cast,
        "empty_crew_rows": empty_crew,
        "memory_mb": mem_mb,
    }


def check_id_space_compatibility(movies_df: pd.DataFrame, credits_df: pd.DataFrame) -> dict[str, Any]:
    """Document coincidental overlap between MovieLens movieId and TMDB id."""
    ml_ids = set(pd.to_numeric(movies_df["movieId"], errors="coerce").dropna().astype(int).tolist())
    tmdb_ids = set(pd.to_numeric(credits_df["id"], errors="coerce").dropna().astype(int).tolist())
    overlap = ml_ids & tmdb_ids
    return {
        "movielens_unique_ids": len(ml_ids),
        "tmdb_unique_ids": len(tmdb_ids),
        "coincidental_integer_overlap": len(overlap),
        "safe_to_join_directly": False,
        "reason": (
            "movies.csv uses MovieLens movieId while credits.csv uses TMDB id. "
            "For example, movieId=2 is 'Jumanji (1995)' whereas TMDB id=2 is 'Ariel', "
            "and movieId=11 is 'American President, The (1995)' whereas TMDB id=11 is 'Star Wars'. "
            "A verified links.csv / links_small.csv mapping file is required before joining."
        ),
    }


def run_dataset_validation(save_path: str | Path | None = None) -> dict[str, Any]:
    """Discover and validate all available datasets and save JSON report."""
    cfg = load_config()
    discovery = discover_datasets(cfg)
    report: dict[str, Any] = {"discovery": discovery, "validations": {}}

    movies_df = None
    credits_df = None

    if discovery["has_movielens"]:
        movies_df = load_movielens_movies()
        report["validations"]["movies_csv"] = validate_movielens_movies(movies_df)

    if discovery["has_credits"]:
        credits_df = load_tmdb_credits()
        report["validations"]["credits_csv"] = validate_tmdb_credits(credits_df)

    if movies_df is not None and credits_df is not None :
        report["id_compatibility_check"] = check_id_space_compatibility(movies_df, credits_df)

    for name, required in {
        "tmdb_metadata": ["id", "imdb_id", "title", "genres", "release_date", "overview"],
        "tmdb_keywords": ["id", "keywords"],
        "links_full": ["movieId", "imdbId", "tmdbId"],
        "links_small": ["movieId", "imdbId", "tmdbId"],
        "ratings_small": ["userId", "movieId", "rating", "timestamp"],
        "ratings_full": ["userId", "movieId", "rating", "timestamp"],
    }.items():
        info = discovery["files"][name]
        if not info["exists"]:
            continue
        rows, nulls = 0, {}
        for frame in pd.read_csv(resolve_path(info["path"]), chunksize=50000, low_memory=False):
            if not set(required).issubset(frame.columns):
                raise ValueError(f"Missing columns in {name}: {set(required)-set(frame.columns)}")
            rows += len(frame)
            for key, val in frame.isna().sum().items():
                nulls[key] = nulls.get(key, 0) + int(val)
        report["validations"][name] = dict(rows=rows, cols=len(nulls), null_counts=nulls,
                                           columns=list(nulls), valid=True)
    out_path = resolve_path(save_path or Path(cfg["paths"]["interim_dir"]) / "dataset_validation_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Saved dataset validation report to %s", out_path)
    return report
