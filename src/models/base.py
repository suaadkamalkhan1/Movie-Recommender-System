"""Common abstract interface and memory helpers for all recommendation models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy import sparse


def sparse_matrix_mb(matrix: sparse.spmatrix | np.ndarray) -> float:
    """Return memory footprint in MiB of a sparse or dense matrix."""
    if sparse.issparse(matrix):
        total = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    else:
        total = np.asarray(matrix).nbytes
    return round(total / (1024 * 1024), 4)


def top_k_exclude_self(
    scores: np.ndarray,
    query_idx: int,
    top_n: int,
    candidate_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select top-N indices and scores excluding ``query_idx`` safely (fixes tie bug)."""
    work = np.asarray(scores, dtype=np.float32).copy()
    if candidate_mask is not None:
        work[~candidate_mask] = -np.inf
    if 0 <= query_idx < len(work):
        work[query_idx] = -np.inf

    n_valid = int(np.sum(np.isfinite(work)))
    k = min(max(int(top_n), 0), n_valid)
    if k == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)

    if k < len(work):
        part_idx = np.argpartition(work, -k)[-k:]
        order = np.argsort(work[part_idx])[::-1]
        best_idx = part_idx[order]
    else:
        best_idx = np.argsort(work)[::-1][:k]

    return best_idx.astype(np.int64), work[best_idx].astype(np.float32)


class BaseItemRecommender(ABC):
    """Base class for item-to-item content recommenders indexed by unique item ID."""

    name: str = "base"
    uses_title_tokens: bool = False

    def __init__(self) -> None:
        self.item_ids: list[int] = []
        self.id_to_idx: dict[int, int] = {}
        self.fit_time_sec: float = 0.0
        self.memory_mb: float = 0.0
        self.params: dict[str, Any] = {}

    def _build_id_map(self, item_ids: list[int]) -> None:
        self.item_ids = [int(i) for i in item_ids]
        self.id_to_idx = {mid: idx for idx, mid in enumerate(self.item_ids)}

    @abstractmethod
    def fit(self, item_ids: list[int], documents: list[str], **kwargs: Any) -> "BaseItemRecommender":
        """Fit vectorizer / index on corpus."""

    @abstractmethod
    def recommend_similar_indices(
        self,
        query_idx: int,
        top_n: int = 10,
        candidate_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (indices, similarity_scores) excluding ``query_idx``."""

    def recommend_similar(
        self,
        item_id: int,
        top_n: int = 10,
        candidate_mask: np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        """Return list of (item_id, score) excluding the queried item."""
        if int(item_id) not in self.id_to_idx:
            return []
        q_idx = self.id_to_idx[int(item_id)]
        idxs, scores = self.recommend_similar_indices(q_idx, top_n=top_n, candidate_mask=candidate_mask)
        return [(self.item_ids[int(i)], float(s)) for i, s in zip(idxs, scores)]
