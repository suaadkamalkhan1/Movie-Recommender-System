"""Hybrid recommendation engine combining content-based and collaborative scores.

Supports:
- Weighted normalized score fusion: ``alpha * cf_score + (1 - alpha) * content_score``
- Reciprocal Rank Fusion (RRF)
- Automatic content-based fallback for cold-start items
- Automatic popularity/catalog fallback for cold-start users
"""

from __future__ import annotations

from typing import Any


def _min_max_normalize(score_map: dict[int, float]) -> dict[int, float]:
    if not score_map:
        return {}
    vals = list(score_map.values())
    lo, hi = min(vals), max(vals)
    if hi - lo <= 1e-12:
        return {k: 1.0 for k in score_map}
    return {k: (v - lo) / (hi - lo) for k, v in score_map.items()}


class HybridRecommender:
    """Combines collaborative filtering and content-based recommenders cleanly."""

    name = "hybrid_recommender"

    def __init__(
        self,
        cf_model: Any | None = None,
        content_model: Any | None = None,
        popularity_model: Any | None = None,
        alpha: float = 0.6,
        fusion_method: str = "weighted",
        rrf_k: int = 60,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.cf_model = cf_model
        self.content_model = content_model
        self.popularity_model = popularity_model
        self.alpha = float(alpha)
        self.fusion_method = fusion_method
        self.rrf_k = int(rrf_k)

    def recommend(
        self,
        user_id: int | None = None,
        liked_item_ids: list[int] | None = None,
        top_n: int = 10,
        candidate_pool: int = 100,
    ) -> list[tuple[int, float]]:
        """Generate hybrid top-N recommendations with graceful cold-start fallbacks."""
        cf_recs: list[tuple[int, float]] = []
        content_recs: list[tuple[int, float]] = []

        if self.cf_model is not None and user_id is not None:
            cf_recs = self.cf_model.recommend_for_user(user_id, top_n=candidate_pool, exclude_seen=True)

        seen = set(liked_item_ids or [])
        if self.cf_model is not None and user_id in self.cf_model.user_to_idx:
            row = self.cf_model.user_item[self.cf_model.user_to_idx[user_id]]
            seen.update(self.cf_model.item_ids[i] for i in row.indices)
        cf_recs = [(mid, score) for mid, score in cf_recs if mid not in seen]
        if self.content_model is not None and liked_item_ids:
            liked_idxs = [
                self.content_model.id_to_idx[mid]
                for mid in liked_item_ids
                if mid in self.content_model.id_to_idx
            ]
            if liked_idxs:
                idxs, scores = self.content_model.recommend_from_profile_indices(
                    liked_idxs,
                    top_n=candidate_pool,
                    exclude_indices={self.content_model.id_to_idx[i] for i in seen if i in self.content_model.id_to_idx},
                )
                content_recs = [(self.content_model.item_ids[int(i)], float(s)) for i, s in zip(idxs, scores)]

        # Cold-start fallbacks
        if not cf_recs and not content_recs:
            if self.popularity_model is not None:
                return [(i, v) for i, v in self.popularity_model.recommend_top(top_n=top_n + len(seen)) if i not in seen][:top_n]
            return []
        if not cf_recs:
            return content_recs[:top_n]
        if not content_recs:
            return cf_recs[:top_n]

        if self.fusion_method == "rrf":
            fused: dict[int, float] = {}
            for rank, (item_id, _) in enumerate(cf_recs, start=1):
                fused[item_id] = fused.get(item_id, 0.0) + self.alpha / (self.rrf_k + rank)
            for rank, (item_id, _) in enumerate(content_recs, start=1):
                fused[item_id] = fused.get(item_id, 0.0) + (1.0 - self.alpha) / (self.rrf_k + rank)
        else:
            cf_norm = _min_max_normalize(dict(cf_recs))
            cb_norm = _min_max_normalize(dict(content_recs))
            all_ids = set(cf_norm) | set(cb_norm)
            fused = {
                mid: self.alpha * cf_norm.get(mid, 0.0) + (1.0 - self.alpha) * cb_norm.get(mid, 0.0)
                for mid in all_ids
            }

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_n]
