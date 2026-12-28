"""Latent Semantic Analysis (TF-IDF + TruncatedSVD) dense content recommender.

Provides a genuine dense latent-factor content representation suitable for student
CPU/RAM budgets (without requiring multi-GB transformer weights or internet access).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.models.base import BaseItemRecommender, sparse_matrix_mb, top_k_exclude_self


class LSAContentRecommender(BaseItemRecommender):
    """Dense low-rank semantic content model using TF-IDF -> TruncatedSVD -> L2 cosine."""

    name = "tfidf_lsa_svd"

    def __init__(
        self,
        n_components: int = 100,
        max_features: int | None = 10000,
        min_df: int | float = 1,
        max_df: int | float = 0.90,
        ngram_range: tuple[int, int] = (1, 2),
        random_state: int = 42,
        uses_title_tokens: bool = True,
    ) -> None:
        super().__init__()
        self.uses_title_tokens = uses_title_tokens
        self.n_components = n_components
        self.random_state = random_state
        self.params = {
            "n_components": n_components,
            "max_features": max_features,
            "min_df": min_df,
            "max_df": max_df,
            "ngram_range": tuple(ngram_range),
            "random_state": random_state,
        }
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=tuple(ngram_range),
            sublinear_tf=True,
            norm="l2",
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
        )
        self.svd: TruncatedSVD | None = None
        self.embeddings: np.ndarray | None = None
        self.explained_variance_ratio_sum: float = 0.0

    def fit(self, item_ids: list[int], documents: list[str], **kwargs: Any) -> "LSAContentRecommender":
        t0 = time.perf_counter()
        self._build_id_map(item_ids)
        tfidf_mat = self.vectorizer.fit_transform(documents)
        max_k = min(self.n_components, max(tfidf_mat.shape[1] - 1, 1), max(tfidf_mat.shape[0] - 1, 1))
        self.svd = TruncatedSVD(n_components=max_k, random_state=self.random_state)
        dense = self.svd.fit_transform(tfidf_mat).astype(np.float32)
        self.embeddings = normalize(dense, norm="l2", axis=1, copy=False).astype(np.float32)
        self.explained_variance_ratio_sum = float(self.svd.explained_variance_ratio_.sum())
        self.fit_time_sec = time.perf_counter() - t0
        self.memory_mb = sparse_matrix_mb(self.embeddings)
        self.params["effective_components"] = int(max_k)
        self.params["explained_variance_ratio_sum"] = round(self.explained_variance_ratio_sum, 4)
        self.params["vocab_size"] = int(len(self.vectorizer.vocabulary_))
        return self

    def recommend_similar_indices(
        self,
        query_idx: int,
        top_n: int = 10,
        candidate_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        sims = self.embeddings @ self.embeddings[query_idx]
        return top_k_exclude_self(sims, query_idx, top_n, candidate_mask)
