"""Sparse CF indexes for the ratings benchmark and session ranker."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


class CollaborativeFilterBase:
    """Sparse user-item matrix helper shared across CF models."""

    name: str = "cf_base"

    def __init__(self) -> None:
        self.user_ids: list[int] = []
        self.item_ids: list[int] = []
        self.user_to_idx: dict[int, int] = {}
        self.item_to_idx: dict[int, int] = {}
        self.user_item: sparse.csr_matrix | None = None
        self.global_mean: float = 0.0
        self.fit_time_sec: float = 0.0

    def _build_interaction_matrix(
        self,
        ratings_df: pd.DataFrame,
        user_col: str = "userId",
        item_col: str = "movieId",
        rating_col: str = "rating",
    ) -> sparse.csr_matrix:
        self.user_ids = sorted(ratings_df[user_col].astype(int).unique().tolist())
        self.item_ids = sorted(ratings_df[item_col].astype(int).unique().tolist())
        self.user_to_idx = {u: i for i, u in enumerate(self.user_ids)}
        self.item_to_idx = {m: i for i, m in enumerate(self.item_ids)}

        rows = ratings_df[user_col].astype(int).map(self.user_to_idx).to_numpy()
        cols = ratings_df[item_col].astype(int).map(self.item_to_idx).to_numpy()
        vals = ratings_df[rating_col].astype(np.float32).to_numpy()
        self.global_mean = float(vals.mean()) if len(vals) else 0.0
        mat = sparse.csr_matrix((vals, (rows, cols)), shape=(len(self.user_ids), len(self.item_ids)), dtype=np.float32)
        self.user_item = mat
        return mat


class ItemBasedCF(CollaborativeFilterBase):
    """Sparse item-based cosine collaborative filtering."""

    name = "item_based_cf"

    def __init__(self) -> None:
        super().__init__()
        self.item_vectors: sparse.csr_matrix | None = None

    def fit(self, ratings_df: pd.DataFrame) -> "ItemBasedCF":
        t0 = time.perf_counter()
        mat = self._build_interaction_matrix(ratings_df)
        self.item_vectors = normalize(mat.T.tocsr(), norm="l2", axis=1)
        self.fit_time_sec = time.perf_counter() - t0
        return self

    def recommend_for_user(
        self,
        user_id: int,
        top_n: int = 10,
        exclude_seen: bool = True,
    ) -> list[tuple[int, float]]:
        if int(user_id) not in self.user_to_idx:
            return []
        u_idx = self.user_to_idx[int(user_id)]
        u_row = self.user_item[u_idx]
        if u_row.nnz == 0:
            return []
        # Weighted sum of item similarities: (item_vectors @ (item_vectors.T @ u_row.T))
        liked_profile = self.item_vectors.T.dot(u_row.T).toarray().ravel()
        scores = self.item_vectors.dot(liked_profile).ravel().astype(np.float32)
        if exclude_seen:
            seen_cols = u_row.indices
            scores[seen_cols] = -np.inf
        k = min(top_n, int(np.sum(np.isfinite(scores))))
        if k <= 0:
            return []
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(self.item_ids[int(i)], float(scores[int(i)])) for i in top_idx]


class UserBasedCF(CollaborativeFilterBase):
    """Sparse user-based cosine collaborative filtering."""

    name = "user_based_cf"

    def __init__(self, n_neighbors: int = 30) -> None:
        super().__init__()
        self.n_neighbors = n_neighbors
        self.user_vectors: sparse.csr_matrix | None = None

    def fit(self, ratings_df: pd.DataFrame) -> "UserBasedCF":
        t0 = time.perf_counter()
        mat = self._build_interaction_matrix(ratings_df)
        self.user_vectors = normalize(mat, norm="l2", axis=1)
        self.fit_time_sec = time.perf_counter() - t0
        return self

    def recommend_for_user(
        self,
        user_id: int,
        top_n: int = 10,
        exclude_seen: bool = True,
    ) -> list[tuple[int, float]]:
        if int(user_id) not in self.user_to_idx:
            return []
        u_idx = self.user_to_idx[int(user_id)]
        sims = (self.user_vectors[u_idx] @ self.user_vectors.T).toarray().ravel()
        sims[u_idx] = -np.inf
        k_nbr = min(self.n_neighbors, len(sims) - 1)
        nbr_idx = np.argpartition(sims, -k_nbr)[-k_nbr:]
        nbr_sims = np.maximum(sims[nbr_idx], 0.0).astype(np.float32)
        if nbr_sims.sum() <= 0:
            return []
        scores = (self.user_item[nbr_idx].T.dot(nbr_sims) / (nbr_sims.sum() + 1e-8)).ravel().astype(np.float32)
        if exclude_seen:
            scores[self.user_item[u_idx].indices] = -np.inf
        k = min(top_n, int(np.sum(np.isfinite(scores))))
        if k <= 0:
            return []
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(self.item_ids[int(i)], float(scores[int(i)])) for i in top_idx]


class SVDMatrixFactorizationCF(CollaborativeFilterBase):
    """Mean-centered TruncatedSVD latent-factor collaborative filtering."""

    name = "svd_matrix_factorization"

    def __init__(self, n_factors: int = 50, random_state: int = 42) -> None:
        super().__init__()
        self.n_factors = n_factors
        self.random_state = random_state
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.user_biases: np.ndarray | None = None

    def fit(self, ratings_df: pd.DataFrame) -> "SVDMatrixFactorizationCF":
        t0 = time.perf_counter()
        mat = self._build_interaction_matrix(ratings_df)
        n_users, n_items = mat.shape

        # Compute per-user mean on observed entries to reduce bias without densifying
        sums = np.asarray(mat.sum(axis=1)).ravel()
        counts = np.diff(mat.indptr)
        user_means = np.where(counts > 0, sums / np.maximum(counts, 1), self.global_mean).astype(np.float32)
        self.user_biases = user_means

        # Build sparse mean-centered matrix (only observed entries centered)
        coo = mat.tocoo()
        centered_vals = coo.data - user_means[coo.row]
        centered_mat = sparse.csr_matrix((centered_vals, (coo.row, coo.col)), shape=mat.shape, dtype=np.float32)

        k = min(self.n_factors, max(n_users - 1, 1), max(n_items - 1, 1))
        svd = TruncatedSVD(n_components=k, random_state=self.random_state)
        self.user_factors = svd.fit_transform(centered_mat).astype(np.float32)
        self.item_factors = svd.components_.T.astype(np.float32)
        self.fit_time_sec = time.perf_counter() - t0
        return self

    def predict_rating(self, user_id: int, item_id: int) -> float:
        """Predict explicit rating for a (user, item) pair with fallback."""
        u_idx = self.user_to_idx.get(int(user_id))
        i_idx = self.item_to_idx.get(int(item_id))
        if u_idx is None:
            return self.global_mean
        if i_idx is None:
            return float(self.user_biases[u_idx])
        pred = float(self.user_biases[u_idx] + np.dot(self.user_factors[u_idx], self.item_factors[i_idx]))
        return float(np.clip(pred, 0.5, 5.0))

    def recommend_for_user(
        self,
        user_id: int,
        top_n: int = 10,
        exclude_seen: bool = True,
    ) -> list[tuple[int, float]]:
        if int(user_id) not in self.user_to_idx:
            return []
        u_idx = self.user_to_idx[int(user_id)]
        scores = (self.user_biases[u_idx] + self.item_factors @ self.user_factors[u_idx]).astype(np.float32)
        if exclude_seen:
            scores[self.user_item[u_idx].indices] = -np.inf
        k = min(top_n, int(np.sum(np.isfinite(scores))))
        if k <= 0:
            return []
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(self.item_ids[int(i)], float(scores[int(i)])) for i in top_idx]
