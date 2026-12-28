"""Baseline recommenders: Popularity (ratings-based) and Catalog Discovery (metadata-only).

Supports:
1. Ratings-based IMDB weighted rating baseline (when ratings/vote stats are available).
2. Honest metadata-only baseline (when only movies.csv exists): ranks by genre focus
   and release recency — explicitly NOT labeled as user popularity.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from src.models.base import BaseItemRecommender


class CatalogBaselineRecommender(BaseItemRecommender):
    """Non-personalized baseline for cold-start discovery.

    When ratings/vote counts exist, computes training-only weighted rating (Bayesian
    average: ``(v / (v + m)) * R + (m / (v + m)) * C``).
    When no ratings exist (movies.csv only), ranks deterministically by a transparent
    metadata discovery score (has listed genres + release year recency + genre focus).
    """

    name = "catalog_baseline"
    uses_title_tokens = False

    def __init__(self, mode: str = "auto", min_votes_quantile: float = 0.75) -> None:
        super().__init__()
        self.mode = mode
        self.min_votes_quantile = min_votes_quantile
        self.scores: np.ndarray = np.array([], dtype=np.float32)
        self.effective_mode: str = "metadata_recency"
        self.params = {"mode": mode, "min_votes_quantile": min_votes_quantile}

    def fit(
        self,
        item_ids: list[int],
        documents: list[str] | None = None,
        metadata_df: pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> "CatalogBaselineRecommender":
        t0 = time.perf_counter()
        self._build_id_map(item_ids)
        n = len(item_ids)

        if metadata_df is not None and {"vote_average", "vote_count"}.issubset(metadata_df.columns) and self.mode in ("auto", "weighted_rating"):
            votes = pd.to_numeric(metadata_df["vote_count"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            ratings = pd.to_numeric(metadata_df["vote_average"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            positive_mask = votes > 0
            c = float(ratings[positive_mask].mean()) if positive_mask.any() else 0.0
            m = float(np.quantile(votes[positive_mask], self.min_votes_quantile)) if positive_mask.any() else 1.0
            m = max(m, 1.0)
            wr = (votes / (votes + m)) * ratings + (m / (votes + m)) * c
            # Normalize to [0, 1]
            self.scores = (wr / 10.0).astype(np.float32)
            self.effective_mode = "imdb_weighted_rating"
        elif metadata_df is not None and "release_year" in metadata_df.columns:
            # Honest metadata-only baseline (NO fake ratings!)
            years = pd.to_numeric(metadata_df["release_year"], errors="coerce").to_numpy(dtype=np.float64)
            valid_y = years[~np.isnan(years)]
            y_min = float(valid_y.min()) if len(valid_y) else 1900.0
            y_max = float(valid_y.max()) if len(valid_y) else 2018.0
            recency = np.where(np.isnan(years), 0.0, (years - y_min) / max(y_max - y_min, 1.0))

            if "genre_count" in metadata_df.columns:
                gc = metadata_df["genre_count"].to_numpy(dtype=np.float64)
                has_genre = (gc > 0).astype(np.float64)
                # Gentle genre-richness bonus normalized 0..1 (capped at 5)
                focus = np.minimum(gc, 5.0) / 5.0
                self.scores = (0.55 * recency + 0.30 * has_genre + 0.15 * focus).astype(np.float32)
            else:
                self.scores = recency.astype(np.float32)
            self.effective_mode = "metadata_recency_baseline"
        else:
            self.scores = np.zeros(n, dtype=np.float32)
            self.effective_mode = "uniform_fallback"

        self.fit_time_sec = time.perf_counter() - t0
        self.memory_mb = round(self.scores.nbytes / (1024 * 1024), 4)
        self.params["effective_mode"] = self.effective_mode
        return self

    def recommend_similar_indices(
        self,
        query_idx: int,
        top_n: int = 10,
        candidate_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        from src.models.base import top_k_exclude_self
        return top_k_exclude_self(self.scores, query_idx, top_n, candidate_mask)

    def recommend_top(self, top_n: int = 10, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        """Return top-N non-personalized items (optionally filtered by boolean mask)."""
        work = self.scores.copy()
        if mask is not None:
            work[~mask] = -np.inf
        k = min(top_n, int(np.sum(np.isfinite(work))))
        if k <= 0:
            return []
        order = np.argsort(work)[::-1][:k]
        return [(self.item_ids[int(i)], float(work[int(i)])) for i in order]
