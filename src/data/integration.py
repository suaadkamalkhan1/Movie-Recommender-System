"""Validate film identities and keep rating events independent of catalog aggregates."""
from __future__ import annotations

import pandas as pd


def integer_keys(values):
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.where((numeric > 0) & (numeric % 1 == 0)).astype("Int64")


def integrate_catalog(movies, links, metadata, credits=None):
    """Left join on the publisher's bridge. Require agreement with IMDb in metadata."""
    bridge = links[["movieId", "imdbId", "tmdbId"]].copy()
    for col in bridge:
        bridge[col] = integer_keys(bridge[col])
    bridge = bridge.dropna().drop_duplicates()
    if bridge.movieId.duplicated().any():
        raise ValueError("Ambiguous MovieLens movieId in links")
    bridge = bridge.rename(columns={"tmdbId": "tmdb_id"})
    bridge = bridge[bridge.movieId.isin(movies.movieId)]
    if metadata is not None:
        columns = ["tmdb_id", "imdb_id", "overview", "original_language", "runtime",
                   "poster_path", "popularity", "vote_average", "vote_count", "keywords_list"]
        meta = metadata.reindex(columns=columns).copy()
        meta["imdbId"] = integer_keys(meta.pop("imdb_id").str.extract(r"^tt(\d+)$", expand=False))
        bridge = bridge.merge(meta, on=["tmdb_id", "imdbId"], validate="many_to_one")
    if credits is not None:
        bridge = bridge.merge(credits[["tmdb_id", "top_cast", "directors"]], how="left",
                              on="tmdb_id", validate="many_to_one")
    catalog = movies.merge(bridge, how="left", on="movieId", validate="one_to_one")
    for col in ["keywords_list", "top_cast", "directors"]:
        if col in catalog:
            catalog[col] = catalog[col].map(lambda x: list(x) if isinstance(x, list) or hasattr(x, "tolist") else [])
    return catalog


def clean_ratings(raw, movie_ids):
    """Use first observation per pair so a later rerating cannot replace earlier history."""
    df = raw[["userId", "movieId", "rating", "timestamp"]].copy()
    for col in ["userId", "movieId", "timestamp"]:
        df[col] = integer_keys(df[col])
    df["rating"] = pd.to_numeric(df.rating, errors="coerce")
    df = df.dropna()
    df = df[df.rating.between(0.5, 5) & ((df.rating * 2) % 1 == 0)]
    df = df.sort_values(["userId", "timestamp", "movieId"], kind="stable")
    df = df.drop_duplicates(["userId", "movieId"], keep="first")
    return df[df.movieId.isin(movie_ids)].astype({
        "userId": "int64", "movieId": "int64", "timestamp": "int64", "rating": "float32",
    }).reset_index(drop=True)
