"""Sparse K-Nearest Neighbors content recommender (cosine distance).

NOTE (academic honesty): With identical L2-normalized TF-IDF features, brute-force
cosine-distance KNN produces mathematically equivalent rankings to cosine-similarity
retrieval. We implement it explicitly to compare indexing/retrieval latency and memory
trade-offs cleanly without falsely claiming it is a distinct learned representation.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from src.models.base import BaseItemRecommender, sparse_matrix_mb


class SparseKNNRecommender(BaseItemRecommender):
    """NearestNeighbors(metric='cosine', algorithm='brute') on sparse TF-IDF vectors."""

    name = "tfidf_knn"

    def __init__(
        self,
        n_neighbors: int = 21,
        max_features: int | None = 10000,
        min_df: int | float = 1,
        max_df: int | float = 0.90,
        ngram_range: tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        uses_title_tokens: bool = True,
    ) -> None:
        super().__init__()
        self.uses_title_tokens = uses_title_tokens
        self.n_neighbors = n_neighbors
        self.params = {
            "n_neighbors": n_neighbors,
            "metric": "cosine",
            "algorithm": "brute",
            "max_features": max_features,
            "min_df": min_df,
            "max_df": max_df,
            "ngram_range": tuple(ngram_range),
            "sublinear_tf": sublinear_tf,
        }
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=tuple(ngram_range),
            sublinear_tf=sublinear_tf,
            norm="l2",
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
        )
        self.knn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine", algorithm="brute")
        self.matrix = None

    def fit(self, item_ids: list[int], documents: list[str], **kwargs: Any) -> "SparseKNNRecommender":
        t0 = time.perf_counter()
        self._build_id_map(item_ids)
        self.matrix = self.vectorizer.fit_transform(documents).tocsr().astype(np.float32)
        k_fit = min(self.n_neighbors, len(item_ids))
        self.knn.set_params(n_neighbors=k_fit)
        self.knn.fit(self.matrix)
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
        n_total = len(self.item_ids)
        k_query = min(max(top_n + 5, self.n_neighbors) if candidate_mask is None else n_total, n_total)
        distances, indices = self.knn.kneighbors(self.matrix[query_idx], n_neighbors=k_query)
        dists = distances.ravel()
        idxs = indices.ravel()
        sims = (1.0 - dists).astype(np.float32)

        out_idx: list[int] = []
        out_sim: list[float] = []
        for idx, sim in zip(idxs, sims):
            ii = int(idx)
            if ii == query_idx:
                continue
            if candidate_mask is not None and not candidate_mask[ii]:
                continue
            out_idx.append(ii)
            out_sim.append(float(sim))
            if len(out_idx) >= top_n:
                break
        return np.array(out_idx, dtype=np.int64), np.array(out_sim, dtype=np.float32)
