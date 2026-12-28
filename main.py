"""Backward-compatible wrapper preserving CineMatch v1 public functions.

Upgraded v2 delegates all recommendation logic to ``src.recommendation.service``
while fixing the original bugs:
  - Duplicate-title crash (indexes by movieId instead of raw title)
  - Self-recommendation tie bug (excludes query item by index)
  - Inconsistent genre sorting (ranks cleanly via catalog discovery baseline)
  - Dense N×N cosine matrix removed (computes sparse top-K on-the-fly)
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from src.recommendation.service import RecommendationService


@lru_cache(maxsize=1)
def get_service() -> RecommendationService:
    return RecommendationService()


def recommend_movies(title: str, top_n: int = 5) -> pd.DataFrame:
    """Return top-N similar movies for a title using the selected TF-IDF model."""
    svc = get_service()
    matches = svc.search_movies(title, limit=1)
    if not matches:
        return pd.DataFrame(columns=["movieId", "title", "genres", "similarity_score"])
    res = svc.recommend_similar(matches[0]["movieId"], top_n=top_n)
    if not res or not res["recommendations"]:
        return pd.DataFrame(columns=["movieId", "title", "genres", "similarity_score"])
    rows = [
        {
            "movieId": r["movieId"],
            "title": r["display_title"],
            "genres": r["genres"],
            "similarity_score": r["similarity_score"],
        }
        for r in res["recommendations"]
    ]
    return pd.DataFrame(rows)


def recommend_by_genre(genre: str, top_n: int = 5) -> pd.DataFrame:
    """Return top-N movies in a genre using the catalog discovery baseline."""
    svc = get_service()
    res = svc.list_movies(genre=genre, sort_by="discovery", page=1, page_size=top_n)
    rows = [
        {
            "movieId": r["movieId"],
            "title": r["display_title"],
            "genres": r["genres"],
        }
        for r in res["items"]
    ]
    return pd.DataFrame(rows)
