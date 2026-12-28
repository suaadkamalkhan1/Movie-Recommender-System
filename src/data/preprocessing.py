"""Reproducible data cleaning and preprocessing pipelines.

Handles:
1. MovieLens ``movies.csv`` -> ``data/processed/movies_processed.parquet``
2. TMDB ``credits.csv`` -> ``data/processed/credits_processed.parquet``
3. Full Kaggle join (auto-activated when movies_metadata.csv + links/ratings exist)

Every step logs before/after shapes and appends to a structured cleaning summary.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.integration import clean_ratings, integrate_catalog, integer_keys
from src.data.loader import discover_datasets, load_movielens_movies, load_optional_csv, load_tmdb_credits
from src.data.parsers import (
    clean_movielens_title,
    extract_crew_summary,
    extract_names,
    extract_top_cast,
    extract_year_from_title,
    split_genres_pipe, safe_parse_list,
)
from src.utils.config import ensure_dirs, load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

_TITLE_NORM_RE = re.compile(r"[^a-z0-9\s]+")


def _normalize_search_text(text: str) -> str:
    return re.sub(r"\s+", " ", _TITLE_NORM_RE.sub(" ", text.lower())).strip()


def _decade_bucket(year: float | int | None) -> str:
    if year is None or pd.isna(year):
        return "Unknown"
    y = int(year)
    return f"{(y // 10) * 10}s"


def preprocess_movielens_movies(
    df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Clean MovieLens ``movies.csv`` and return processed DataFrame + cleaning log."""
    cfg = cfg or load_config()
    pre = cfg["preprocessing"]
    unknown_label = pre.get("unknown_genre_label", "(no genres listed)")
    min_year = int(pre.get("min_year", 1874))
    max_year = int(pre.get("max_year", 2026))

    summary: list[dict[str, Any]] = []
    out = df.copy()
    initial_n = len(out)

    # 1. Strip whitespace and validate movieId
    out["movieId"] = integer_keys(out["movieId"])
    bad_ids = int(out["movieId"].isna().sum())
    if bad_ids > 0:
        out = out.dropna(subset=["movieId"]).copy()
    out["movieId"] = out["movieId"].astype("int64")
    summary.append({
        "dataset": "movies.csv",
        "issue": "Invalid or missing movieId values",
        "affected_records": bad_ids,
        "technique": "Coerce to numeric; drop unparseable IDs; cast to int64",
        "reason": "movieId is the primary identifier and must be a valid integer.",
        "remaining_records": int(len(out)),
    })

    # 2. Deduplicate movieId
    dup_ids = int(out["movieId"].duplicated().sum())
    if dup_ids > 0:
        out = out.drop_duplicates(subset=["movieId"], keep="first").copy()
    summary.append({
        "dataset": "movies.csv",
        "issue": "Duplicate movieId primary keys",
        "affected_records": dup_ids,
        "technique": "Drop duplicate movieId rows keeping first occurrence",
        "reason": "Primary keys must uniquely identify each catalog item.",
        "remaining_records": int(len(out)),
    })

    # 3. Clean titles and flag duplicate title strings (do NOT drop distinct movies!)
    out["title_raw"] = out["title"].fillna("").astype(str).str.strip()
    dup_title_count = int(out["title_raw"].duplicated(keep=False).sum())
    dup_title_groups = int(out.loc[out["title_raw"].duplicated(keep=False), "title_raw"].nunique())
    out["has_duplicate_title"] = out["title_raw"].duplicated(keep=False)
    out["release_year"] = out["title_raw"].apply(
        lambda t: extract_year_from_title(t, min_year=min_year, max_year=max_year)
    )
    missing_year = int(out["release_year"].isna().sum())
    out["release_year"] = out["release_year"].astype("Int64")
    out["decade"] = out["release_year"].apply(_decade_bucket)
    out["title_clean"] = out["title_raw"].apply(lambda t: clean_movielens_title(t, move_leading_article=True))
    out["display_title"] = out.apply(
        lambda r: f"{r['title_clean']} ({int(r['release_year'])})"
        if pd.notna(r["release_year"])
        else r["title_clean"],
        axis=1,
    )
    out["title_search"] = out["title_clean"].apply(_normalize_search_text)

    summary.append({
        "dataset": "movies.csv",
        "issue": "Duplicate movie titles across distinct movieIds",
        "affected_records": dup_title_count,
        "technique": f"Flag {dup_title_groups} duplicate title groups; index models by movieId, never raw title",
        "reason": "Fixes original main.py crash where duplicate titles returned a Series instead of an integer index, without discarding valid catalog entries.",
        "remaining_records": int(len(out)),
    })
    summary.append({
        "dataset": "movies.csv",
        "issue": "Release year embedded in title (some missing)",
        "affected_records": missing_year,
        "technique": "Regex extract (YYYY) into nullable Int64 release_year & decade bucket; clean leading articles",
        "reason": "Enables temporal EDA, era filtering, decade features, and cleaner UI display titles.",
        "remaining_records": int(len(out)),
    })

    # 4. Parse genres and handle '(no genres listed)'
    genres_parsed = [split_genres_pipe(g, unknown_label=unknown_label) for g in out["genres"].fillna("").tolist()]
    out["genres_list"] = pd.Series(genres_parsed, index=out.index, dtype="object")
    no_genre_count = sum(1 for gs in genres_parsed if len(gs) == 0)
    out["has_genres"] = [len(gs) > 0 for gs in genres_parsed]
    out["genre_count"] = pd.Series([len(gs) for gs in genres_parsed], index=out.index, dtype="int16")
    out["genres_clean"] = ["|".join(gs) if len(gs) > 0 else "" for gs in genres_parsed]
    out["primary_genre"] = [gs[0] if len(gs) > 0 else "Unlisted" for gs in genres_parsed]

    summary.append({
        "dataset": "movies.csv",
        "issue": f"Placeholder genre label '{unknown_label}'",
        "affected_records": no_genre_count,
        "technique": "Convert placeholder to empty genre list; flag has_genres=False instead of dropping",
        "reason": "Prevents fake genre category from polluting similarity vectors and UI genre dropdowns.",
        "remaining_records": int(len(out)),
    })

    # 5. Add clean disambiguated label for exact duplicate titles
    out["unique_label"] = out.apply(
        lambda r: f"{r['display_title']} [ID:{r['movieId']}]" if r["has_duplicate_title"] else r["display_title"],
        axis=1,
    )

    out = out.sort_values("movieId").reset_index(drop=True)
    # Keep tidy columns with parquet-friendly types
    keep_cols = [
        "movieId",
        "title_raw",
        "title_clean",
        "display_title",
        "unique_label",
        "title_search",
        "release_year",
        "decade",
        "genres_clean",
        "genres_list",
        "primary_genre",
        "genre_count",
        "has_genres",
        "has_duplicate_title",
    ]
    out = out[keep_cols]
    logger.info(
        "Preprocessed movies.csv: %d -> %d rows (%d duplicate-title rows flagged, %d no-genre rows cleaned, %d missing year)",
        initial_n, len(out), dup_title_count, no_genre_count, missing_year,
    )
    return out, summary


def preprocess_tmdb_credits(
    df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Safely parse and deduplicate TMDB ``credits.csv``."""
    cfg = cfg or load_config()
    top_cast_n = int(cfg["preprocessing"].get("top_cast_count", 5))
    summary: list[dict[str, Any]] = []
    out = df.copy()
    initial_n = len(out)

    # 1. Validate numeric TMDB IDs
    out["tmdb_id"] = integer_keys(out["id"])
    bad_ids = int(out["tmdb_id"].isna().sum())
    if bad_ids > 0:
        out = out.dropna(subset=["tmdb_id"]).copy()
    out["tmdb_id"] = out["tmdb_id"].astype("int64")
    summary.append({
        "dataset": "credits.csv",
        "issue": "Invalid non-numeric TMDB id values",
        "affected_records": bad_ids,
        "technique": "Coerce to numeric; drop invalid rows; cast to int64",
        "reason": "TMDB id is the foreign/primary key required for entity integrity.",
        "remaining_records": int(len(out)),
    })

    # 2. Compute raw payload length to deterministically resolve duplicate IDs
    out["_payload_len"] = (
        out["cast"].fillna("").astype(str).str.len()
        + out["crew"].fillna("").astype(str).str.len()
    )
    dup_extra = int(out["tmdb_id"].duplicated().sum())
    out = out.sort_values(["tmdb_id", "_payload_len"], ascending=[True, False])
    out = out.drop_duplicates(subset=["tmdb_id"], keep="first").reset_index(drop=True)
    summary.append({
        "dataset": "credits.csv",
        "issue": "Duplicate TMDB id records",
        "affected_records": dup_extra,
        "technique": "Sort by total cast+crew payload completeness descending; keep richest record per tmdb_id",
        "reason": "Prevents many-to-many join duplication and preserves the most complete credits record.",
        "remaining_records": int(len(out)),
    })

    # 3. Safely parse cast and crew via ast.literal_eval (never eval())
    logger.info("Safely parsing cast & crew for %d unique TMDB credit records...", len(out))
    top_cast_col: list[list[str]] = []
    cast_count_col: list[int] = []
    directors_col: list[list[str]] = []
    writers_col: list[list[str]] = []
    producers_col: list[list[str]] = []
    composers_col: list[list[str]] = []
    cinematographers_col: list[list[str]] = []
    crew_count_col: list[int] = []

    raw_casts = out["cast"].tolist()
    raw_crews = out["crew"].tolist()
    for rc, rcr in zip(raw_casts, raw_crews):
        cast = safe_parse_list(rc)
        cast_names_top = extract_top_cast(cast, top_n=top_cast_n)
        c_cnt = len(cast)
        cs = extract_crew_summary(rcr)
        top_cast_col.append(cast_names_top)
        cast_count_col.append(int(c_cnt))
        directors_col.append(cs["directors"])
        writers_col.append(cs["writers"])
        producers_col.append(cs["producers"])
        composers_col.append(cs["composers"])
        cinematographers_col.append(cs["cinematographers"])
        crew_count_col.append(int(cs["crew_count"]))

    processed = pd.DataFrame({
        "tmdb_id": out["tmdb_id"].values,
        "top_cast": pd.Series(top_cast_col, dtype="object"),
        "top_cast_str": ["|".join(x) for x in top_cast_col],
        "cast_count": pd.Series(cast_count_col, dtype="int32"),
        "directors": pd.Series(directors_col, dtype="object"),
        "director_str": ["|".join(x) for x in directors_col],
        "writers": pd.Series(writers_col, dtype="object"),
        "writers_str": ["|".join(x) for x in writers_col],
        "producers": pd.Series(producers_col, dtype="object"),
        "producers_str": ["|".join(x) for x in producers_col],
        "composers": pd.Series(composers_col, dtype="object"),
        "composers_str": ["|".join(x) for x in composers_col],
        "cinematographers": pd.Series(cinematographers_col, dtype="object"),
        "cinematographers_str": ["|".join(x) for x in cinematographers_col],
        "crew_count": pd.Series(crew_count_col, dtype="int32"),
    })
    processed["has_cast"] = processed["cast_count"] > 0
    processed["has_director"] = [len(d) > 0 for d in directors_col]
    processed["has_crew"] = processed["crew_count"] > 0

    empty_cast_n = int((~processed["has_cast"]).sum())
    empty_dir_n = int((~processed["has_director"]).sum())
    summary.append({
        "dataset": "credits.csv",
        "issue": "Empty cast payloads ('[]')",
        "affected_records": empty_cast_n,
        "technique": "Safe ast.literal_eval parsing; represent as empty list and flag has_cast=False",
        "reason": "Retains records with crew/director information while allowing models to handle missing cast safely.",
        "remaining_records": int(len(processed)),
    })
    summary.append({
        "dataset": "credits.csv",
        "issue": "Records missing a credited Director",
        "affected_records": empty_dir_n,
        "technique": "Safe crew job filtering ('Director'); empty list when missing; flag has_director=False",
        "reason": "Avoids fabricating directors while enabling clean director-based filtering and evaluation.",
        "remaining_records": int(len(processed)),
    })

    logger.info(
        "Preprocessed credits.csv: %d -> %d unique TMDB records (empty cast=%d, missing director=%d)",
        initial_n, len(processed), empty_cast_n, empty_dir_n,
    )
    return processed, summary


def preprocess_tmdb_metadata_if_available(
    cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame | None, list[dict[str, Any]]]:
    """Optional Full-Kaggle preprocessor for ``movies_metadata.csv`` + ``keywords.csv``.

    Runs automatically only when ``movies_metadata.csv`` is actually present on disk.
    """
    cfg = cfg or load_config()
    meta_raw = load_optional_csv("tmdb_metadata", cfg, low_memory=False)
    if meta_raw is None:
        return None, []

    summary: list[dict[str, Any]] = []
    df = meta_raw.copy()
    initial_n = len(df)
    df["tmdb_id"] = integer_keys(df["id"])
    bad_ids = int(df["tmdb_id"].isna().sum())
    df = df.dropna(subset=["tmdb_id"]).copy()
    df["tmdb_id"] = df["tmdb_id"].astype("int64")
    summary.append({
        "dataset": "movies_metadata.csv",
        "issue": "Malformed non-numeric TMDB id rows (e.g., date strings)",
        "affected_records": bad_ids,
        "technique": "Coerce to numeric; drop invalid rows; cast to int64",
        "reason": "Prevents join errors caused by shifted CSV rows in The Movies Dataset.",
        "remaining_records": int(len(df)),
    })

    dup_ids = int(df["tmdb_id"].duplicated().sum())
    df = df.drop_duplicates(subset=["tmdb_id"], keep="first").reset_index(drop=True)
    summary.append({
        "dataset": "movies_metadata.csv",
        "issue": "Duplicate TMDB id rows",
        "affected_records": dup_ids,
        "technique": "Drop duplicate tmdb_id keeping first record",
        "reason": "Guarantees 1-to-1 joins with credits and keywords.",
        "remaining_records": int(len(df)),
    })

    df["release_date_parsed"] = pd.to_datetime(df.get("release_date"), errors="coerce")
    df["release_year"] = df["release_date_parsed"].dt.year.astype("Int64")
    df["genres_list"] = df["genres"].apply(extract_names) if "genres" in df.columns else [[] for _ in range(len(df))]
    df["overview"] = df.get("overview", pd.Series("", index=df.index)).fillna("").astype(str)
    for col in ("budget", "revenue", "runtime", "popularity", "vote_average", "vote_count"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Treat zero budget/revenue as unknown (NaN)
    for col in ("budget", "revenue"):
        if col in df.columns:
            zeros = int((df[col] == 0).sum())
            df.loc[df[col] == 0, col] = pd.NA
            summary.append({
                "dataset": "movies_metadata.csv",
                "issue": f"Zero {col} representing unknown values",
                "affected_records": zeros,
                "technique": "Replace 0 with NaN",
                "reason": "Prevents unknown financials from distorting summary statistics and correlations.",
                "remaining_records": int(len(df)),
            })

    kw_raw = load_optional_csv("tmdb_keywords", cfg)
    if kw_raw is not None:
        kw = kw_raw.copy()
        kw["tmdb_id"] = integer_keys(kw["id"])
        kw = kw.dropna(subset=["tmdb_id"]).drop_duplicates(subset=["tmdb_id"], keep="first")
        kw["tmdb_id"] = kw["tmdb_id"].astype("int64")
        kw["keywords_list"] = kw["keywords"].apply(extract_names)
        summary.append(dict(dataset="keywords.csv", issue="Invalid or duplicate TMDB keys",
                            affected_records=len(kw_raw) - len(kw), remaining_records=len(kw),
                            technique="Keep first valid row per id", reason="Avoid multiplying titles"))
        df = df.merge(kw[["tmdb_id", "keywords_list"]], on="tmdb_id", how="left")
        df["keywords_list"] = df["keywords_list"].apply(lambda x: x if isinstance(x, list) else [])
    else:
        df["keywords_list"] = [[] for _ in range(len(df))]

    logger.info("Preprocessed movies_metadata.csv: %d -> %d rows", initial_n, len(df))
    return df, summary


def run_preprocessing_pipeline(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run full preprocessing for all currently available real datasets."""
    cfg = cfg or load_config()
    ensure_dirs(cfg)
    discovery = discover_datasets(cfg)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    all_summary: list[dict[str, Any]] = []
    outputs: dict[str, Any] = {"mode": discovery["mode"], "files_written": []}

    outputs["sha256"] = {k: f["fingerprint"] for k, f in discovery["files"].items() if f["exists"]}
    credits_proc = None
    if discovery["has_movielens"]:
        movies_raw = load_optional_csv("movielens_movies", cfg, dtype="string")
        movies_proc, s_ml = preprocess_movielens_movies(movies_raw, cfg)
        out_path = processed_dir / "movies_processed.parquet"
        movies_proc.to_parquet(out_path, index=False)
        all_summary.extend(s_ml)
        outputs["movies_rows"] = int(len(movies_proc))
        outputs["files_written"].append(str(out_path))

    if discovery["has_credits"]:
        credits_raw = load_optional_csv("tmdb_credits", cfg, dtype="string")
        credits_proc, s_cr = preprocess_tmdb_credits(credits_raw, cfg)
        out_path = processed_dir / "credits_processed.parquet"
        del credits_raw
        credits_proc.to_parquet(out_path, index=False)
        all_summary.extend(s_cr)
        outputs["credits_rows"] = int(len(credits_proc))
        outputs["files_written"].append(str(out_path))

    meta_proc, s_meta = preprocess_tmdb_metadata_if_available(cfg)
    if meta_proc is not None:
        out_path = processed_dir / "tmdb_metadata_processed.parquet"
        meta_proc.to_parquet(out_path, index=False)
        all_summary.extend(s_meta)
        outputs["tmdb_metadata_rows"] = int(len(meta_proc))
        outputs["files_written"].append(str(out_path))

    if discovery["has_movielens"] and discovery["has_links"]:
        link_key = "links_full" if discovery["files"]["links_full"]["exists"] else "links_small"
        links = load_optional_csv(link_key, cfg)
        if link_key == "links_full" and discovery["files"]["links_small"]["exists"]:
            small = load_optional_csv("links_small", cfg)
            common = links.merge(small, on="movieId", validate="one_to_one").dropna()
            if ((common.tmdbId_x != common.tmdbId_y) | (common.imdbId_x != common.imdbId_y)).any():
                raise ValueError("Conflicting full and small links")
        catalog = integrate_catalog(movies_proc, links, meta_proc, credits_proc)
        matched = int(catalog.tmdb_id.notna().sum())
        outputs["linked_movies"] = matched
        all_summary.append(dict(dataset=cfg["datasets"][link_key], issue="Catalog titles without verified match",
                                affected_records=len(catalog)-matched, remaining_records=matched,
                                technique="MovieLens link and matching IMDb when metadata present",
                                reason="Keep unmatched movies without unverified enrichment"))
        out_path = processed_dir / "catalog.parquet"
        catalog.to_parquet(out_path, index=False)
        outputs["files_written"].append(str(out_path))
    if discovery["has_movielens"] and discovery["has_ratings"]:
        small = discovery["files"]["ratings_small"]["exists"]
        key = "ratings_small" if small else "ratings_full"
        # Bound memory on the full archive with a deterministic user cohort.
        if small:
            raw = load_optional_csv(key, cfg)
            initial = len(raw)
        else:
            chunks, initial = [], 0
            for chunk in load_optional_csv(key, cfg, chunksize=100_000):
                initial += len(chunk)
                chunks.append(chunk[chunk.userId.between(1, 1000)])
            raw = pd.concat(chunks, ignore_index=True)
        ratings = clean_ratings(raw, movies_proc.movieId)
        if ratings.empty:
            raise ValueError("No valid ratings match the MovieLens catalog")
        outputs.update(ratings_rows=len(ratings), rating_users=int(ratings.userId.nunique()),
                       rated_movies=int(ratings.movieId.nunique()), ratings_source=cfg["datasets"][key])
        all_summary.append(dict(dataset=outputs["ratings_source"], issue="Outside cohort or catalog, invalid or repeated",
                                affected_records=initial-len(ratings), remaining_records=len(ratings),
                                technique=("All users" if small else "Users 1–1000") + ", first valid rating per pair",
                                reason="Match the serving catalog and avoid repeat observations"))
        out_path = processed_dir / "ratings.parquet"
        ratings.to_parquet(out_path, index=False)
        outputs["files_written"].append(str(out_path))
    outputs["files_written"] = [Path(p).name for p in outputs["files_written"]]
    summary_df = pd.DataFrame(all_summary)
    summary_csv = processed_dir / "cleaning_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    outputs["cleaning_summary_path"] = summary_csv.name

    (processed_dir / "manifest.json").write_text(json.dumps(outputs, indent=2))
    # Also persist summary JSON for dashboard & presentation assets
    pres_dir = resolve_path(cfg["paths"]["presentation_dir"]) / "07_preprocessing_summary"
    pres_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(pres_dir / "cleaning_summary.csv", index=False)
    with (pres_dir / "preprocessing_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(outputs, fh, indent=2)

    return outputs
