"""Unified RecommendationService loading saved processed data and artifacts.

Used by both the FastAPI backend (app/backend) and the Streamlit UI (app/frontend)
so business logic is never duplicated and models are never retrained per request.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.models.profile import unit_range
from src.utils.config import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _to_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
        return [str(x) for x in val]
    return []


class RecommendationService:
    """Thread-safe read-only recommendation & analytics service."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        processed_dir = resolve_path(self.cfg["paths"]["processed_dir"])
        models_dir = resolve_path(self.cfg["paths"]["models_dir"])
        metrics_dir = resolve_path(self.cfg["paths"]["metrics_dir"])

        self.metrics_manifest = json.loads((metrics_dir / "model_metrics.json").read_text())
        self.selection = self.metrics_manifest["selected_production_model"]
        self.selected_key = self.selection["model_key"]
        self.prep = self.metrics_manifest["preprocessing"]
        if json.loads((processed_dir / "manifest.json").read_text()) != self.prep:
            raise ValueError("Data and model versions differ. Re-run scripts/run_experiments.py.")
        catalog = "catalog.parquet" if "linked_movies" in self.prep else "movies_processed.parquet"
        self.movies_df = pd.read_parquet(processed_dir / catalog)
        self.profile_model = None
        if self.selection.get("personalization"):
            selected = self.selection["personalization"]
            self.profile_model = joblib.load(models_dir / Path(selected["artifact_path"]).name)
            aggregates = pd.read_parquet(processed_dir / "discovery_ratings.parquet")
            self.movies_df = self.movies_df.merge(aggregates, how="left", on="movieId", validate="one_to_one")
            if self.profile_model.item_ids != sorted(aggregates.movieId.tolist()) or self.profile_model.kind != selected["model"]:
                raise ValueError("Ranking artifact disagrees with the selected model or ratings")
            self.profile_positions = np.array([i for i, m in enumerate(self.movies_df.movieId)
                                               if m in self.profile_model.id_to_idx])
            if self.movies_df.iloc[self.profile_positions].movieId.tolist() != self.profile_model.item_ids:
                raise ValueError("Profile catalog out of order")
        self.movies_df["genres_list"] = self.movies_df["genres_list"].apply(_to_list)
        self.id_to_pos: dict[int, int] = {
            int(mid): pos for pos, mid in enumerate(self.movies_df["movieId"].astype(int).tolist())
        }

        # Load credits dataset if preprocessed
        credits_path = processed_dir / "credits_processed.parquet"
        self.credits_df: pd.DataFrame | None = None
        self.tmdb_id_to_pos: dict[int, int] = {}
        if credits_path.exists():
            self.credits_df = pd.read_parquet(credits_path)
            for col in ("top_cast", "directors", "writers", "producers", "composers", "cinematographers"):
                if col in self.credits_df.columns:
                    self.credits_df[col] = self.credits_df[col].apply(_to_list)
            self.tmdb_id_to_pos = {
                int(tid): pos for pos, tid in enumerate(self.credits_df["tmdb_id"].astype(int).tolist())
            }

        # Load fitted models (no retraining at request time!)
        self.content_model = joblib.load(models_dir / "tfidf_weighted.joblib")
        self.genres_model = joblib.load(models_dir / "tfidf_genres.joblib")
        self.baseline_model = joblib.load(models_dir / "catalog_baseline.joblib")
        self.bow_model = joblib.load(models_dir / "bow_weighted.joblib") if (models_dir / "bow_weighted.joblib").exists() else None
        self.lsa_model = joblib.load(models_dir / "tfidf_lsa_weighted.joblib") if (models_dir / "tfidf_lsa_weighted.joblib").exists() else None
        self.credits_model = joblib.load(models_dir / "credits_tfidf_full.joblib") if (models_dir / "credits_tfidf_full.joblib").exists() else None

        # Available model registry for UI switching
        self.model_registry: dict[str, Any] = {
            "tfidf_weighted": self.content_model,
            "tfidf_genres": self.genres_model,
            "catalog_baseline": self.baseline_model,
        }
        if self.bow_model is not None:
            self.model_registry["bow_weighted"] = self.bow_model
        if self.lsa_model is not None:
            self.model_registry["tfidf_lsa"] = self.lsa_model

        # Precompute genre lists and decades
        genre_set: set[str] = set()
        for gs in self.movies_df["genres_list"]:
            genre_set.update(gs)
        self.all_genres: list[str] = sorted(genre_set)
        self.all_decades: list[str] = sorted(
            [d for d in self.movies_df["decade"].dropna().unique().tolist() if d != "Unknown"],
            reverse=True,
        )

        self.model_registry["bow_genres"] = joblib.load(models_dir / "bow_genres.joblib")
        self.model_registry["tfidf_lsa_weighted"] = self.model_registry.pop("tfidf_lsa")
        if any(model.item_ids != self.movies_df.movieId.tolist() for model in self.model_registry.values()):
            raise ValueError("Catalog and content artifacts are out of sync")
        self.credit_titles = {}
        if "tmdb_metadata_rows" in self.prep:
            meta = pd.read_parquet(processed_dir / "tmdb_metadata_processed.parquet", columns=["tmdb_id", "title"])
            self.credit_titles = meta.dropna().set_index("tmdb_id").title.to_dict()

        cleaning_path = processed_dir / "cleaning_summary.csv"
        self.cleaning_summary: list[dict[str, Any]] = []
        if cleaning_path.exists():
            self.cleaning_summary = pd.read_csv(cleaning_path).fillna("").to_dict(orient="records")

        logger.info(
            "RecommendationService ready: %d movies, %d genres, %d credits, %d models loaded",
            len(self.movies_df),
            len(self.all_genres),
            len(self.credits_df) if self.credits_df is not None else 0,
            len(self.model_registry),
        )

    def _serialize_movie(self, pos: int, score: float | None = None, explanation: str | None = None, shared_terms: list[str] | None = None) -> dict[str, Any]:
        row = self.movies_df.iloc[pos]
        year_val = row["release_year"]
        item: dict[str, Any] = {
            "movieId": int(row["movieId"]),
            "title_raw": str(row["title_raw"]),
            "title_clean": str(row["title_clean"]),
            "display_title": str(row["display_title"]),
            "unique_label": str(row["unique_label"]),
            "release_year": int(year_val) if pd.notna(year_val) else None,
            "decade": str(row["decade"]),
            "genres": list(row["genres_list"]),
            "primary_genre": str(row["primary_genre"]),
            "genre_count": int(row["genre_count"]),
            "has_duplicate_title": bool(row["has_duplicate_title"]),
            "poster_url": None, "poster_fallback": None,
            "top_cast": _to_list(row.get("top_cast")),
            "directors": _to_list(row.get("directors")),
            "keywords": _to_list(row.get("keywords_list")),
            "rating_count": int(row["size"]) if pd.notna(row.get("size")) else 0,
            "rating_mean": round(float(row["mean"]), 2) if pd.notna(row.get("mean")) else None,
        }
        for col in ("overview", "original_language", "runtime", "tmdb_id"):
            if pd.notna(row.get(col)):
                item[col] = int(row[col]) if col in ("runtime", "tmdb_id") else str(row[col])
        if pd.notna(row.get("imdbId")):
            item["poster_url"] = f"https://images.metahub.space/poster/medium/tt{int(row['imdbId']):07d}/img"
        poster = row.get("poster_path")
        if isinstance(poster, str) and re.fullmatch(r"/[a-zA-Z0-9_-]+[.]jpg", poster):
            item["poster_fallback"] = "https://image.tmdb.org/t/p/w342" + poster
        if score is not None:
            item["similarity_score"] = round(float(score), 4)
        if explanation is not None:
            item["explanation"] = explanation
        if shared_terms is not None:
            item["shared_terms"] = shared_terms
        return item

    def list_genres(self) -> list[dict[str, Any]]:
        counts: dict[str, int] = {}
        for gs in self.movies_df["genres_list"]:
            for g in gs:
                counts[g] = counts.get(g, 0) + 1
        return [{"genre": g, "count": counts.get(g, 0)} for g in self.all_genres]

    def list_movies(
        self,
        genre: str | None = None,
        decade: str | None = None,
        sort_by: str = "discovery",
        page: int = 1,
        page_size: int = 24,
    ) -> dict[str, Any]:
        df = self.movies_df
        mask = np.ones(len(df), dtype=bool)
        if genre and genre != "All":
            mask &= df["genres_list"].apply(lambda gs: genre in gs).to_numpy()
        if decade and decade != "All":
            mask &= (df["decade"] == decade).to_numpy()

        positions = np.where(mask)[0]
        if sort_by in {"popular", "top_rated"} and "size" in df:
            counts = df["size"].fillna(0).to_numpy()
            values = counts if sort_by == "popular" else df["mean"].fillna(0).to_numpy()
            positions = positions[counts[positions] >= (1 if sort_by == "popular" else 20)]
            positions = positions[np.lexsort((-counts[positions], -values[positions]))]
        elif sort_by == "discovery":
            order = np.argsort(self.baseline_model.scores[positions])[::-1]
            positions = positions[order]
        elif sort_by == "newest":
            years = df["release_year"].fillna(-1).to_numpy()[positions]
            order = np.argsort(years)[::-1]
            positions = positions[order]
        elif sort_by == "oldest":
            years = df["release_year"].fillna(9999).to_numpy()[positions]
            order = np.argsort(years)
            positions = positions[order]
        elif sort_by == "title":
            titles = df["title_clean"].str.lower().to_numpy()[positions]
            order = np.argsort(titles)
            positions = positions[order]

        total = int(len(positions))
        page = max(1, int(page))
        page_size = max(1, min(int(page_size), 100))
        start = (page - 1) * page_size
        end = start + page_size
        items = [self._serialize_movie(int(p)) for p in positions[start:end]]
        return {"total": total, "page": page, "page_size": page_size, "items": items}

    def search_movies(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        q = (query or "").strip().lower()
        if not q:
            return []
        raw_hits = self.movies_df["display_title"].str.lower().str.contains(q, regex=False, na=False)
        clean_hits = self.movies_df["title_search"].str.contains(q, regex=False, na=False)
        original = self.movies_df["title_raw"].str.lower().str.contains(q, regex=False, na=False)
        hits_pos = np.where((raw_hits | clean_hits | original).to_numpy())[0]
        if len(hits_pos) == 0:
            return []
        # Rank exact prefix matches first, then shorter titles, then recency
        def rank_key(pos: int) -> tuple[int, int, float]:
            t = str(self.movies_df.iloc[pos]["title_clean"]).lower()
            exact = 0 if t == q else (1 if t.startswith(q) else 2)
            return (exact, len(t), -float(self.baseline_model.scores[pos]))

        ranked = sorted(hits_pos.tolist(), key=rank_key)[:limit]
        return [self._serialize_movie(p) for p in ranked]

    def get_movie(self, movie_id: int) -> dict[str, Any] | None:
        pos = self.id_to_pos.get(int(movie_id))
        if pos is None:
            return None
        return self._serialize_movie(pos)

    def _build_explanation(self, q_pos: int, r_pos: int, model_key: str, shared_terms: list[str]) -> str:
        q_row = self.movies_df.iloc[q_pos]
        r_row = self.movies_df.iloc[r_pos]
        q_genres = set(q_row["genres_list"])
        r_genres = set(r_row["genres_list"])
        common_genres = sorted(q_genres & r_genres)
        if model_key == "catalog_baseline":
            return "Ranked by recency and genre information, independently of this movie."
        parts: list[str] = []
        if common_genres:
            parts.append(f"Shares genre(s): {', '.join(common_genres)}")
        if not model_key.endswith("_genres") and q_row["decade"] == r_row["decade"] and q_row["decade"] != "Unknown":
            parts.append(f"same era ({q_row['decade']})")
        readable_terms = [t for t in shared_terms if not t.startswith("genre_") and not t.startswith("decade_")]
        if readable_terms and model_key != "tfidf_genres":
            parts.append(f"title cues: {', '.join(readable_terms[:3])}")
        if not parts:
            parts.append("closest vector neighbor in the selected feature space")
        return "; ".join(parts) + "."

    def recommend_similar(
        self,
        movie_id: int,
        top_n: int = 10,
        model_key: str | None = None,
        genre_filter: str | None = None,
        decade_filter: str | None = None,
    ) -> dict[str, Any] | None:
        pos = self.id_to_pos.get(int(movie_id))
        if pos is None:
            return None
        effective_key = model_key or self.selected_key
        if effective_key == "tfidf_lsa":
            effective_key = "tfidf_lsa_weighted"
        model = self.model_registry[effective_key]

        mask: np.ndarray | None = None
        if (genre_filter and genre_filter != "All") or (decade_filter and decade_filter != "All"):
            mask = np.ones(len(self.movies_df), dtype=bool)
            if genre_filter and genre_filter != "All":
                mask &= self.movies_df["genres_list"].apply(lambda gs: genre_filter in gs).to_numpy()
            if decade_filter and decade_filter != "All":
                mask &= (self.movies_df["decade"] == decade_filter).to_numpy()

        q_idx = model.id_to_idx[int(movie_id)]
        rec_idxs, rec_scores = model.recommend_similar_indices(q_idx, top_n=top_n, candidate_mask=mask)

        results: list[dict[str, Any]] = []
        for r_idx, sc in zip(rec_idxs, rec_scores):
            if sc <= 0:
                continue
            r_mid = model.item_ids[int(r_idx)]
            r_pos = self.id_to_pos[r_mid]
            shared: list[str] = []
            if hasattr(model, "get_shared_terms"):
                shared = [t for t, _ in model.get_shared_terms(q_idx, int(r_idx), max_terms=6)]
            explanation = self._build_explanation(pos, r_pos, effective_key, shared)
            results.append(self._serialize_movie(r_pos, score=float(sc), explanation=explanation, shared_terms=shared))

        return {
            "query_movie": self._serialize_movie(pos),
            "model_used": effective_key,
            "score_type": "cosine_similarity" if effective_key != "catalog_baseline" else "metadata_discovery_score",
            "score_note": "Recency and genre coverage score." if effective_key == "catalog_baseline" else (
                "Similarity score reflects vector closeness in feature space, NOT prediction accuracy or user rating probability."
            ),
            "recommendations": results,
        }

    def recommend_personalized(
        self,
        liked_movie_ids: list[int],
        ratings_map: dict[int, float] | None = None,
        preferred_genres: list[str] | None = None,
        top_n: int = 10,
    ) -> dict[str, Any]:
        """Use the evaluated profile ranker, falling back for new users or unseen seeds."""
        history = {int(mid): float((ratings_map or {}).get(mid, 4.0))
                   for mid in liked_movie_ids if int(mid) in self.id_to_pos}
        mask = np.ones(len(self.movies_df), dtype=bool)
        if preferred_genres:
            mask = self.movies_df.genres_list.apply(lambda g: bool(set(g).intersection(preferred_genres))).to_numpy(copy=True)
        for mid in history:
            mask[self.id_to_pos[mid]] = False
        likes = [mid for mid, value in history.items() if value > 3]
        model = self.profile_model
        if not likes:
            strategy = "cold_start_catalog_fallback"
            if model is not None:
                counts = self.movies_df["size"].fillna(0).to_numpy()
                order = np.argsort(-counts, kind="stable")
                ranked = [(int(self.movies_df.movieId.iloc[i]), None) for i in order if mask[i] and counts[i]][:top_n]
                note = "Popular among historical raters. Rate a movie above 3 to personalize."
            else:
                ranked = self.baseline_model.recommend_top(top_n=top_n, mask=mask)
                note = "Discovery by recency and genre coverage."
        elif model is None or not any(mid in model.id_to_idx for mid in likes):
            strategy = "tfidf_user_profile_content_based"
            indices = [self.id_to_pos[mid] for mid in likes]
            idx, scores = self.content_model.recommend_from_profile_indices(
                indices, weights=[history[m] - 3 for m in likes], top_n=top_n, candidate_mask=mask)
            ranked = [(self.content_model.item_ids[i], s) for i, s in zip(idx, scores) if s > 0]
            note = "These favorites have no fitted rating history. Using their title, genres and decade."
        else:
            strategy = model.kind
            ranked = model.recommend(history, top_n=top_n, candidate_mask=mask[self.profile_positions])
            note = "Historical ratings and the movies in your session determine this ranking."
            if strategy == "hybrid":
                alpha = model.params["alpha"]
                note = f"Blends {alpha:.0%} collaborative and {1-alpha:.0%} content scores. Higher scores rank first."
                collaborative = alpha * unit_range(model.cf.scores(history))
                content = (1-alpha) * unit_range(model.content.scores(history))
            if any(mid not in model.id_to_idx for mid in likes):
                note += " Only favorites with a fitted rating history contribute."
        items = []
        for mid, score in ranked:
            reason = note
            if strategy == "hybrid":
                i = model.id_to_idx[mid]
                reason = (f"Shared rating patterns contribute {collaborative[i]:.3f} and "
                          f"content similarity contributes {content[i]:.3f} to the ranking score.")
            item = self._serialize_movie(self.id_to_pos[mid], explanation=reason)
            if score is not None:
                item["ranking_score"] = round(float(score), 4)
            items.append(item)
        return dict(strategy=strategy, profile_movie_count=len(history), note=note, recommendations=items)

    def search_credits(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        """Search the larger title index while retaining TMDB keys for the credits model."""
        q = query.strip().casefold()
        if not q:
            return []
        matches = [(tid, title) for tid, title in self.credit_titles.items()
                   if tid in self.tmdb_id_to_pos and q in title.casefold()]
        matches.sort(key=lambda t: (not t[1].casefold().startswith(q), len(t[1]), t[0]))
        return [{"tmdb_id": tid, "title": title} for tid, title in matches[:limit]]

    def recommend_credits_similar(self, tmdb_id: int, top_n: int = 10) -> dict[str, Any] | None:
        """Find TMDB movies with similar cast, directors, and crew from credits.csv."""
        if self.credits_df is None or self.credits_model is None:
            return None
        pos = self.tmdb_id_to_pos.get(int(tmdb_id))
        if pos is None:
            return None
        row = self.credits_df.iloc[pos]
        recs = self.credits_model.recommend_similar(int(tmdb_id), top_n=top_n)
        out: list[dict[str, Any]] = []
        q_cast = set(row["top_cast"])
        q_dir = set(row["directors"])
        for r_tid, score in recs:
            if score <= 0:
                continue
            r_pos = self.tmdb_id_to_pos[r_tid]
            r_row = self.credits_df.iloc[r_pos]
            shared_dir = sorted(q_dir & set(r_row["directors"]))
            shared_cast = sorted(q_cast & set(r_row["top_cast"]))
            reasons = []
            if shared_dir:
                reasons.append(f"Same director: {', '.join(shared_dir)}")
            if shared_cast:
                reasons.append(f"Shared cast: {', '.join(shared_cast[:3])}")
            out.append({
                "tmdb_id": int(r_tid), "title": self.credit_titles.get(r_tid),
                "top_cast": list(r_row["top_cast"]),
                "directors": list(r_row["directors"]),
                "writers": list(r_row["writers"]),
                "cast_count": int(r_row["cast_count"]),
                "crew_count": int(r_row["crew_count"]),
                "cosine_similarity": round(float(score), 4),
                "explanation": "; ".join(reasons) if reasons else "Shared crew/collaborators in TMDB credits.",
            })
        return {
            "query_credit": {
                "tmdb_id": int(row["tmdb_id"]), "title": self.credit_titles.get(tmdb_id),
                "top_cast": list(row["top_cast"]),
                "directors": list(row["directors"]),
                "writers": list(row["writers"]),
                "producers": list(row["producers"]),
                "composers": list(row["composers"]),
                "cinematographers": list(row["cinematographers"]),
                "cast_count": int(row["cast_count"]),
                "crew_count": int(row["crew_count"]),
            },
            "recommendations": out,
        }

    def get_stats(self) -> dict[str, Any]:
        """Return live catalog statistics computed from processed datasets."""
        years = self.movies_df["release_year"].dropna()
        return {
            "movielens_movies": int(len(self.movies_df)),
            "unique_genres": len(self.all_genres),
            "year_min": int(years.min()) if not years.empty else None,
            "year_max": int(years.max()) if not years.empty else None,
            "movies_missing_year": int(self.movies_df["release_year"].isna().sum()),
            "movies_no_genres": int((~self.movies_df["has_genres"]).sum()),
            "duplicate_title_rows": int(self.movies_df["has_duplicate_title"].sum()),
            "tmdb_credits_unique": int(len(self.credits_df)) if self.credits_df is not None else 0,
            "dataset_mode": self.metrics_manifest.get("dataset_mode", "available_only"),
            "missing_kaggle_files": self.metrics_manifest.get("missing_kaggle_files", []),
            "linked_movies": self.prep.get("linked_movies", 0),
            "rating_users": self.prep.get("rating_users", 0),
            "ratings": self.prep.get("ratings_rows", 0),
            "rated_movies": self.prep.get("rated_movies", 0),
            "profile_model": self.profile_model.kind if self.profile_model else None,
        }

    def get_models_info(self) -> list[dict[str, Any]]:
        return sorted([
            dict(model_key=row["model_id"], display_name=row["model_name"],
                 description=row["advantages"], is_selected=row["model_id"] == self.selected_key)
            for row in self.metrics_manifest["movielens_models"] if row["model_id"] in self.model_registry
        ], key=lambda r: not r["is_selected"])

    def get_metrics(self) -> dict[str, Any]:
        return self.metrics_manifest
