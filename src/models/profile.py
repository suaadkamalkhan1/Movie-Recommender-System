"""Full-candidate ranking for anonymous sessions and replay of historical profiles."""
from __future__ import annotations

import time

import numpy as np
from scipy import sparse

from src.features.engineering import build_profile_corpus
from src.models.base import sparse_matrix_mb, top_k_exclude_self
from src.models.collaborative import ItemBasedCF, SVDMatrixFactorizationCF, UserBasedCF
from src.models.content_bow import BoWRecommender
from src.models.content_svd import LSAContentRecommender
from src.models.content_tfidf import TFIDFRecommender


def unit_range(scores):
    """Scale a score vector to [0,1] for weighted fusion."""
    span = np.ptp(scores)
    return (scores - scores.min()) / span if span > 0 else np.zeros_like(scores)


class ProfileRanker:
    """Fold an arbitrary history into the same train-only index used for evaluation."""

    def __init__(self, kind, **params):
        self.kind = kind
        self.params = params

    def fit(self, ratings, catalog, seed=42):
        start = time.perf_counter()
        frame = catalog[catalog.movieId.isin(ratings.movieId)].sort_values("movieId")
        self.item_ids = frame.movieId.astype(int).tolist()
        self.id_to_idx = {mid: i for i, mid in enumerate(self.item_ids)}
        self.popularity = ratings.groupby("movieId").size().reindex(self.item_ids).to_numpy(dtype="float32")
        self.memory_mb = sparse_matrix_mb(self.popularity)
        p = self.params
        if self.kind in {"bow", "tfidf", "lsa"}:
            docs = build_profile_corpus(frame, p["features"], p["genre_weight"])
            kwargs = dict(max_features=p["vocab"], ngram_range=(1, p["ngram"]))
            if self.kind == "lsa":
                self.index = LSAContentRecommender(n_components=p["components"], random_state=seed, **kwargs)
            elif self.kind == "bow":
                self.index = BoWRecommender(**kwargs)
            else:
                self.index = TFIDFRecommender(**kwargs)
            self.index.fit(self.item_ids, docs)
            self.memory_mb += self.index.memory_mb
            if self.kind == "lsa":
                self.memory_mb += sparse_matrix_mb(self.index.svd.components_)
        elif self.kind in {"user_cf", "item_cf", "svd"}:
            if self.kind == "user_cf":
                self.index = UserBasedCF(p["neighbors"])
            elif self.kind == "item_cf":
                self.index = ItemBasedCF()
            else:
                self.index = SVDMatrixFactorizationCF(p["factors"], seed)
            self.index.fit(ratings)
            if self.index.item_ids != self.item_ids:
                raise ValueError("Interactions and serving IDs disagree")
            self.memory_mb += sum(sparse_matrix_mb(x) for x in vars(self.index).values()
                                  if sparse.issparse(x) or isinstance(x, np.ndarray))
        elif self.kind != "popularity":
            raise ValueError(self.kind)
        self.fit_time_sec = time.perf_counter() - start
        return self

    @classmethod
    def hybrid(cls, cf, content, alpha):
        if cf.item_ids != content.item_ids:
            raise ValueError("Fusion requires exactly aligned item IDs")
        model = cls("hybrid", alpha=alpha, cf=cf.kind, cf_params=cf.params,
                    content=content.kind, content_params=content.params)
        model.cf, model.content = cf, content
        model.item_ids, model.id_to_idx = cf.item_ids, cf.id_to_idx
        model.fit_time_sec = cf.fit_time_sec + content.fit_time_sec
        model.memory_mb = cf.memory_mb + content.memory_mb
        return model

    def scores(self, history, user_id=None):
        """Return one item-length vector. Never form an item-by-item matrix."""
        if self.kind == "hybrid":
            a = self.params["alpha"]
            return a * unit_range(self.cf.scores(history, user_id)) + (1-a) * unit_range(self.content.scores(history))
        pairs = [(self.id_to_idx[m], r) for m, r in history.items() if m in self.id_to_idx]
        if self.kind == "popularity" or not pairs:
            return self.popularity
        cols, ratings = zip(*pairs)
        cols = np.asarray(cols)
        ratings = np.asarray(ratings, dtype=np.float32)
        model = self.index
        if self.kind == "svd":
            # This projection equals TruncatedSVD.transform on the centered history.
            profile = (ratings - ratings.mean()) @ model.item_factors[cols]
            if not np.any(profile):
                return self.popularity
            return model.item_factors @ profile
        weights = np.maximum(ratings - 3, 0)
        if not weights.any():
            return self.popularity
        if self.kind in {"tfidf", "bow", "lsa"}:
            vectors = model.embeddings if self.kind == "lsa" else model.matrix
            profile = vectors[cols].T @ weights
            norm = np.linalg.norm(profile)
            return vectors @ (profile / norm) if norm else self.popularity
        if self.kind == "item_cf":
            vectors = model.item_vectors
            return vectors @ (vectors[cols].T @ weights)
        sims = model.user_vectors[:, cols] @ weights
        if user_id in model.user_to_idx:
            sims[model.user_to_idx[user_id]] = 0
        k = min(model.n_neighbors, len(sims))
        best = np.argpartition(sims, -k)[-k:]
        # Query norm is constant across users and cancels in this weighted mean.
        if not sims[best].sum():
            return self.popularity
        return model.user_item[best].T @ (sims[best] / sims[best].sum())

    def recommend(self, history, top_n=10, user_id=None, candidate_mask=None):
        scores = self.scores(history, user_id)
        mask = np.ones(len(scores), dtype=bool) if candidate_mask is None else candidate_mask.copy()
        for mid in history:
            if mid in self.id_to_idx:
                mask[self.id_to_idx[mid]] = False
        idx, values = top_k_exclude_self(scores, -1, top_n, mask)
        return [(self.item_ids[i], float(s)) for i, s in zip(idx, values)]
