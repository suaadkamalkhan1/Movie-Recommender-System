"""TF-IDF + sparse top-K cosine similarity recommender."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.models.base import BaseItemRecommender, sparse_matrix_mb, top_k_exclude_self


class TFIDFRecommender(BaseItemRecommender):
    """Sparse TF-IDF model computing L2-normalized cosine similarity on-the-fly.

    Supports both single-movie similar retrieval and multi-movie user-profile
    personalized recommendation without materializing an N×N matrix.
    """

    name = "tfidf_cosine"

    def __init__(
        self,
        max_features: int | None = 10000,
        min_df: int | float = 1,
        max_df: int | float = 0.90,
        ngram_range: tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        stop_words: str | None = None,
        uses_title_tokens: bool = True,
    ) -> None:
        super().__init__()
        self.uses_title_tokens = uses_title_tokens
        self.params = {
            "max_features": max_features,
            "min_df": min_df,
            "max_df": max_df,
            "ngram_range": tuple(ngram_range),
            "sublinear_tf": sublinear_tf,
            "stop_words": stop_words,
        }
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=tuple(ngram_range),
            sublinear_tf=sublinear_tf,
            stop_words=stop_words,
            norm="l2",
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
        )
        self.matrix = None

    def fit(self, item_ids: list[int], documents: list[str], **kwargs: Any) -> "TFIDFRecommender":
        t0 = time.perf_counter()
        self._build_id_map(item_ids)
        self.matrix = self.vectorizer.fit_transform(documents).tocsr().astype(np.float32)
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
        candidate_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build a weighted TF-IDF user profile vector and retrieve top-N unseen items."""
        if not liked_indices:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        w = np.ones(len(liked_indices), dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
        sub = self.matrix[liked_indices]
        profile = sub.T.dot(w).reshape(1, -1)
        norm = np.linalg.norm(profile)
        if norm > 0:
            profile = profile / norm
        sims = self.matrix.dot(profile.ravel()).ravel().astype(np.float32)
        mask = np.ones(len(self.item_ids), dtype=bool) if candidate_mask is None else candidate_mask.copy()
        if exclude_indices:
            for ei in exclude_indices:
                if 0 <= ei < len(mask):
                    mask[ei] = False
        return top_k_exclude_self(sims, -1, top_n, candidate_mask=mask)

    def get_shared_terms(self, idx_a: int, idx_b: int, max_terms: int = 6) -> list[tuple[str, float]]:
        """Return the highest-contributing shared TF-IDF terms for explainability."""
        vec_a = self.matrix[idx_a]
        vec_b = self.matrix[idx_b]
        prod = vec_a.multiply(vec_b).tocoo()
        if prod.nnz == 0:
            return []
        feature_names = self.vectorizer.get_feature_names_out()
        order = np.argsort(prod.data)[::-1][:max_terms]
        return [(str(feature_names[int(prod.col[o])]), round(float(prod.data[o]), 4)) for o in order]
