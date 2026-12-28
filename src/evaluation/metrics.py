"""Recommendation evaluation metrics (ranking, rating-prediction, and beyond-accuracy)."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Root Mean Squared Error for explicit rating prediction."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    if len(a) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean Absolute Error for explicit rating prediction."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    if len(a) == 0:
        return float("nan")
    return float(np.mean(np.abs(a - b)))


def precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Fraction of top-K recommended items that are relevant."""
    if k <= 0:
        return 0.0
    top_k = list(recommended)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / float(k)


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Fraction of all relevant items captured in top-K recommendations."""
    if not relevant or k <= 0:
        return 0.0
    top_k = list(recommended)[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / float(len(relevant))


def hit_rate_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """1.0 if at least one relevant item appears in top-K, else 0.0."""
    if not relevant or k <= 0:
        return 0.0
    return 1.0 if any(item in relevant for item in list(recommended)[:k]) else 0.0


def reciprocal_rank(recommended: Sequence[int], relevant: set[int], k: int | None = None) -> float:
    """1 / rank of the first relevant item (0.0 if none found within top-K)."""
    items = list(recommended) if k is None else list(recommended)[:k]
    for rank, item in enumerate(items, start=1):
        if item in relevant:
            return 1.0 / float(rank)
    return 0.0


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain @ K (binary relevance)."""
    if not relevant or k <= 0:
        return 0.0
    top_k = list(recommended)[:k]
    dcg = 0.0
    for rank, item in enumerate(top_k, start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(rank + 1.0)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1.0) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def catalog_coverage(recommendation_lists: Iterable[Sequence[int]], total_catalog_size: int) -> float:
    """Proportion of total catalog items recommended at least once across queries."""
    if total_catalog_size <= 0:
        return 0.0
    unique_items: set[int] = set()
    for recs in recommendation_lists:
        unique_items.update(int(x) for x in recs)
    return len(unique_items) / float(total_catalog_size)


def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Jaccard similarity between two attribute sets."""
    if not set_a and not set_b:
        return 0.0
    union = len(set_a | set_b)
    return len(set_a & set_b) / float(union) if union else 0.0


def intra_list_diversity_jaccard(rec_sets: Sequence[set[str]]) -> float:
    """Average pairwise Jaccard distance (1 - Jaccard similarity) within a recommendation list."""
    n = len(rec_sets)
    if n < 2:
        return 0.0
    total_dist = 0.0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total_dist += 1.0 - jaccard_similarity(rec_sets[i], rec_sets[j])
            pairs += 1
    return total_dist / float(pairs) if pairs else 0.0


def list_overlap_ratio(list_a: Sequence[int], list_b: Sequence[int]) -> float:
    """Fraction of shared items between two equal-length recommendation lists."""
    set_a = set(list_a)
    set_b = set(list_b)
    if not set_a and not set_b:
        return 1.0
    denom = max(len(set_a), len(set_b), 1)
    return len(set_a & set_b) / float(denom)
