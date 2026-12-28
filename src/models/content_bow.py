"""Bag of Words (CountVectorizer) + sparse top-K cosine similarity recommender."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.preprocessing import normalize

from src.models.base import BaseItemRecommender, sparse_matrix_mb, top_k_exclude_self


class BoWRecommender(BaseItemRecommender):
    """Sparse Bag-of-Words model computing cosine similarity on-the-fly per query.

    Avoids materializing a full dense N×N similarity matrix.
    """

    name = "bow_cosine"

    def __init__(
        self,
        max_features: int | None = 10000,
        min_df: int | float = 1,
        max_df: int | float = 0.95,
        ngram_range: tuple[int, int] = (1, 2),
        stop_words: str | None = None,
        uses_title_tokens: bool = True,
        binary: bool = False,
    ) -> None:
        super().__init__()
        self.uses_title_tokens = uses_title_tokens
        self.params = {
            "max_features": max_features,
            "min_df": min_df,
            "max_df": max_df,
            "ngram_range": tuple(ngram_range),
            "stop_words": stop_words,
            "binary": binary,
        }
        self.vectorizer = CountVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=tuple(ngram_range),
            stop_words=stop_words,
            binary=binary,
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
        )
        self.matrix = None

    def fit(self, item_ids: list[int], documents: list[str], **kwargs: Any) -> "BoWRecommender":
        t0 = time.perf_counter()
        self._build_id_map(item_ids)
        raw = self.vectorizer.fit_transform(documents)
        # L2-normalize once so cosine similarity reduces to fast dot product (linear_kernel)
        self.matrix = normalize(raw, norm="l2", axis=1, copy=False).tocsr().astype(np.float32)
        self.fit_time_sec = time.perf_counter() - t0
        self.memory_mb = sparse_matrix_mb(self.matrix)
        self.params["vocab_size"] = int(len(self.vectorizer.vocabulary_))
        self.params["nnz"] = int(self.matrix.nnz)
        return self

    def recommend_similar_indices(
        self,
        query_idx: int,
        top_n: int = 10,
        candidate_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        sims = linear_kernel(self.matrix[query_idx], self.matrix).ravel()
        return top_k_exclude_self(sims, query_idx, top_n, candidate_mask)

    def recommend_from_profile_indices(
        self,
        liked_indices: list[int],
        weights: list[float] | None = None,
        top_n: int = 10,
        exclude_indices: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build a weighted centroid profile vector and return top-N unseen items."""
        if not liked_indices:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        w = np.ones(len(liked_indices), dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
        sub = self.matrix[liked_indices]
        profile = sub.T.dot(w).reshape(1, -1)
        norm = np.linalg.norm(profile)
        if norm > 0:
            profile = profile / norm
        sims = self.matrix.dot(profile.ravel()).ravel().astype(np.float32)
        mask = np.ones(len(self.item_ids), dtype=bool)
        if exclude_indices:
            for ei in exclude_indices:
                if 0 <= ei < len(mask):
                    mask[ei] = False
        return top_k_exclude_self(sims, -1, top_n, candidate_mask=mask)
