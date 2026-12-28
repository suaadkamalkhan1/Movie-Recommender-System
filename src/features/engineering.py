"""Feature engineering helpers for content-based and credits-based models.

Uses attribute prefixes and entity normalization so multi-word names (e.g.,
'Tom Hanks' -> 'cast_tomhanks', 'John Lasseter' -> 'dir_johnlasseter') stay
atomic and never collide with title tokens or different attribute types.
"""

from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_MULTI_SPACE = re.compile(r"\s+")


def normalize_entity(name: str) -> str:
    """Collapse a multi-word name/genre into a single lowercase token."""
    return _NON_ALNUM.sub("", str(name).lower().strip())


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation while keeping word boundaries."""
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", str(text).lower())
    return _MULTI_SPACE.sub(" ", cleaned).strip()


def prefixed_tokens(items: Iterable[str], prefix: str, weight: int = 1) -> list[str]:
    """Convert an iterable of entities into repeated prefixed tokens."""
    if weight <= 0:
        return []
    tokens: list[str] = []
    for item in items:
        norm = normalize_entity(item)
        if norm:
            tokens.extend([f"{prefix}_{norm}"] * weight)
    return tokens


def build_movie_feature_corpus(
    df: pd.DataFrame,
    mode: str = "weighted_title_genres_decade",
    genre_weight: int = 2,
    title_weight: int = 1,
    decade_weight: int = 1,
) -> list[str]:
    """Build text documents for MovieLens ``movies_processed`` under various ablations.

    Supported modes:
    - ``genres_only``
    - ``title_only``
    - ``title_genres``
    - ``title_genres_decade``
    - ``weighted_title_genres_decade``
    """
    valid_modes = {
        "genres_only",
        "title_only",
        "title_genres",
        "title_genres_decade",
        "weighted_title_genres_decade",
    }
    if mode not in valid_modes:
        raise ValueError(f"Unknown feature mode '{mode}'. Expected one of {sorted(valid_modes)}")

    titles = df["title_clean"].fillna("").astype(str).tolist()
    genres_all = df["genres_list"].tolist()
    decades = df["decade"].fillna("Unknown").astype(str).tolist()

    docs: list[str] = []
    for title, genres, decade in zip(titles, genres_all, decades):
        g_list = list(genres) if isinstance(genres, (list, tuple)) or hasattr(genres, "__iter__") and not isinstance(genres, str) else []
        parts: list[str] = []

        if mode == "genres_only":
            parts.extend(prefixed_tokens(g_list, "genre", weight=1))
        elif mode == "title_only":
            t_norm = normalize_text(title)
            if t_norm:
                parts.append(t_norm)
        elif mode == "title_genres":
            t_norm = normalize_text(title)
            if t_norm:
                parts.append(t_norm)
            parts.extend(prefixed_tokens(g_list, "genre", weight=1))
        elif mode == "title_genres_decade":
            t_norm = normalize_text(title)
            if t_norm:
                parts.append(t_norm)
            parts.extend(prefixed_tokens(g_list, "genre", weight=1))
            if decade != "Unknown":
                parts.append(f"decade_{decade.lower()}")
        elif mode == "weighted_title_genres_decade":
            t_norm = normalize_text(title)
            if t_norm and title_weight > 0:
                parts.extend([t_norm] * title_weight)
            parts.extend(prefixed_tokens(g_list, "genre", weight=genre_weight))
            if decade != "Unknown" and decade_weight > 0:
                parts.extend([f"decade_{decade.lower()}"] * decade_weight)

        docs.append(" ".join(parts))
    return docs


def build_credits_feature_corpus(
    df: pd.DataFrame,
    mode: str = "weighted_cast_director_crew",
    cast_weight: int = 2,
    director_weight: int = 3,
    writer_weight: int = 2,
    producer_weight: int = 1,
    composer_weight: int = 1,
    cinematographer_weight: int = 1,
) -> list[str]:
    """Build prefixed entity soups for TMDB ``credits_processed``.

    Supported modes:
    - ``cast_only``
    - ``director_only``
    - ``cast_director``
    - ``cast_director_crew``
    - ``weighted_cast_director_crew``
    """
    def _to_list(val) -> list[str]:
        if isinstance(val, list):
            return val
        if hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
            return list(val)
        return []

    cast_col = df["top_cast"].tolist()
    dir_col = df["directors"].tolist()
    wri_col = df["writers"].tolist()
    pro_col = df["producers"].tolist()
    com_col = df["composers"].tolist()
    cin_col = df["cinematographers"].tolist()

    docs: list[str] = []
    for cast_l, dir_l, wri_l, pro_l, com_l, cin_l in zip(
        cast_col, dir_col, wri_col, pro_col, com_col, cin_col
    ):
        parts: list[str] = []
        if mode == "cast_only":
            parts.extend(prefixed_tokens(_to_list(cast_l), "cast", weight=1))
        elif mode == "director_only":
            parts.extend(prefixed_tokens(_to_list(dir_l), "dir", weight=1))
        elif mode == "cast_director":
            parts.extend(prefixed_tokens(_to_list(cast_l), "cast", weight=1))
            parts.extend(prefixed_tokens(_to_list(dir_l), "dir", weight=1))
        elif mode == "cast_director_crew":
            parts.extend(prefixed_tokens(_to_list(cast_l), "cast", weight=1))
            parts.extend(prefixed_tokens(_to_list(dir_l), "dir", weight=1))
            parts.extend(prefixed_tokens(_to_list(wri_l), "wri", weight=1))
            parts.extend(prefixed_tokens(_to_list(pro_l), "pro", weight=1))
            parts.extend(prefixed_tokens(_to_list(com_l), "com", weight=1))
            parts.extend(prefixed_tokens(_to_list(cin_l), "cin", weight=1))
        elif mode == "weighted_cast_director_crew":
            parts.extend(prefixed_tokens(_to_list(cast_l), "cast", weight=cast_weight))
            parts.extend(prefixed_tokens(_to_list(dir_l), "dir", weight=director_weight))
            parts.extend(prefixed_tokens(_to_list(wri_l), "wri", weight=writer_weight))
            parts.extend(prefixed_tokens(_to_list(pro_l), "pro", weight=producer_weight))
            parts.extend(prefixed_tokens(_to_list(com_l), "com", weight=composer_weight))
            parts.extend(prefixed_tokens(_to_list(cin_l), "cin", weight=cinematographer_weight))
        else:
            raise ValueError(f"Unknown credits feature mode: {mode}")
        docs.append(" ".join(parts))
    return docs


def build_profile_corpus(catalog: pd.DataFrame, feature_set: str, genre_weight: int = 2) -> list[str]:
    """Use static text only. Aggregate votes and popularity can reveal future behavior."""
    docs = build_movie_feature_corpus(catalog, genre_weight=genre_weight)
    if feature_set == "basic":
        return docs
    if feature_set not in {"plot", "people", "rich", "language"}:
        raise ValueError(f"Unknown feature set {feature_set}")
    for i, row in enumerate(catalog.itertuples(index=False)):
        tokens = [docs[i]]
        if feature_set != "people":
            if pd.notna(row.overview):
                tokens.append(normalize_text(row.overview))
            tokens.extend(prefixed_tokens(row.keywords_list, "keyword", 2))
        if feature_set != "plot":
            tokens.extend(prefixed_tokens(row.top_cast, "cast", 2))
            tokens.extend(prefixed_tokens(row.directors, "dir", 3))
        if feature_set == "language" and pd.notna(row.original_language):
            tokens.extend(prefixed_tokens([row.original_language], "language", 2))
        docs[i] = " ".join(tokens)
    return docs
