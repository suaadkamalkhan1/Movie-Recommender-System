"""End-to-end reproducible model training, tuning, evaluation, and artifact export."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.loader import discover_datasets, file_fingerprint
from src.evaluation.metrics import (
    catalog_coverage,
    hit_rate_at_k,
    intra_list_diversity_jaccard,
    jaccard_similarity,
    list_overlap_ratio,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.evaluation.ratings import run_rating_experiments
from src.evaluation.splits import split_franchises, build_credits_director_benchmark, build_franchise_proxy_benchmark
from src.features.engineering import build_credits_feature_corpus, build_movie_feature_corpus
from src.models.content_bow import BoWRecommender
from src.models.content_knn import SparseKNNRecommender
from src.models.content_svd import LSAContentRecommender
from src.models.content_tfidf import TFIDFRecommender
from src.models.popularity import CatalogBaselineRecommender
from src.utils.config import ensure_dirs, load_config, resolve_path, set_global_seed
from src.utils.logging_utils import get_logger
from src.utils.tracking import ExperimentTracker

logger = get_logger(__name__)


def _to_genre_set(val: Any) -> set[str]:
    if isinstance(val, (list, tuple, set)):
        return set(str(x) for x in val if x)
    if hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
        return set(str(x) for x in val if x)
    return set()


def evaluate_item_model_on_movies(
    model: Any,
    movies_df: pd.DataFrame,
    benchmark: dict[str, Any],
    coverage_indices: list[int],
    latency_indices: list[int],
) -> dict[str, Any]:
    """Evaluate a MovieLens content model with honest proxy, diversity, coverage, and speed metrics."""
    id_to_idx = model.id_to_idx
    genre_sets = [_to_genre_set(g) for g in movies_df["genres_list"].tolist()]
    decades = movies_df["decade"].fillna("Unknown").astype(str).tolist()
    n_items = len(movies_df)

    # 1. Franchise/series proxy ranking metrics
    p5, p10, r5, r10, ndcg5, ndcg10, hr5, hr10, mrr10 = [], [], [], [], [], [], [], [], []
    for q_mid, rel_set in benchmark["queries"].items():
        if q_mid not in id_to_idx:
            continue
        q_idx = id_to_idx[q_mid]
        rec_idxs, _ = model.recommend_similar_indices(q_idx, top_n=10)
        rec_ids = [model.item_ids[int(i)] for i in rec_idxs]
        p5.append(precision_at_k(rec_ids, rel_set, 5))
        p10.append(precision_at_k(rec_ids, rel_set, 10))
        r5.append(recall_at_k(rec_ids, rel_set, 5))
        r10.append(recall_at_k(rec_ids, rel_set, 10))
        ndcg5.append(ndcg_at_k(rec_ids, rel_set, 5))
        ndcg10.append(ndcg_at_k(rec_ids, rel_set, 10))
        hr5.append(hit_rate_at_k(rec_ids, rel_set, 5))
        hr10.append(hit_rate_at_k(rec_ids, rel_set, 10))
        mrr10.append(reciprocal_rank(rec_ids, rel_set, 10))

    # 2. Coverage, Diversity (ILD), Genre Alignment, Decade Alignment on fixed sample
    rec_lists_cov: list[list[int]] = []
    ild_vals: list[float] = []
    genre_align_vals: list[float] = []
    decade_align_vals: list[float] = []

    for q_idx in coverage_indices:
        rec_idxs, _ = model.recommend_similar_indices(q_idx, top_n=10)
        rec_idx_list = [int(i) for i in rec_idxs]
        rec_lists_cov.append(rec_idx_list)
        rec_g_sets = [genre_sets[i] for i in rec_idx_list]
        ild_vals.append(intra_list_diversity_jaccard(rec_g_sets))
        if rec_idx_list:
            genre_align_vals.append(
                float(np.mean([jaccard_similarity(genre_sets[q_idx], genre_sets[i]) for i in rec_idx_list]))
            )
            decade_align_vals.append(
                float(np.mean([1.0 if (decades[i] == decades[q_idx] and decades[q_idx] != "Unknown") else 0.0 for i in rec_idx_list]))
            )

    # 3. Retrieval latency on fixed sample
    latencies_ms: list[float] = []
    for q_idx in latency_indices:
        t0 = time.perf_counter()
        model.recommend_similar_indices(q_idx, top_n=10)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "franchise_precision@5": round(float(np.mean(p5)), 4),
        "franchise_precision@10": round(float(np.mean(p10)), 4),
        "franchise_recall@5": round(float(np.mean(r5)), 4),
        "franchise_recall@10": round(float(np.mean(r10)), 4),
        "franchise_ndcg@5": round(float(np.mean(ndcg5)), 4),
        "franchise_ndcg@10": round(float(np.mean(ndcg10)), 4),
        "franchise_hit_rate@5": round(float(np.mean(hr5)), 4),
        "franchise_hit_rate@10": round(float(np.mean(hr10)), 4),
        "franchise_mrr@10": round(float(np.mean(mrr10)), 4),
        "genre_jaccard_align@10": round(float(np.mean(genre_align_vals)), 4),
        "decade_align@10": round(float(np.mean(decade_align_vals)), 4),
        "catalog_coverage@10": round(catalog_coverage(rec_lists_cov, n_items), 4),
        "intra_list_diversity@10": round(float(np.mean(ild_vals)), 4),
        "latency_mean_ms": round(float(np.mean(latencies_ms)), 3),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "fit_time_sec": round(float(model.fit_time_sec), 4),
        "matrix_memory_mb": round(float(model.memory_mb), 4),
    }


def evaluate_credits_model(
    model: Any,
    credits_df: pd.DataFrame,
    benchmark: dict[str, Any],
    latency_indices: list[int],
) -> dict[str, Any]:
    """Evaluate a credits.csv model on zero-title-leakage cast→director proxy + coverage + speed."""
    id_to_idx = model.id_to_idx
    n_items = len(credits_df)
    p10, r10, hr10, ndcg10, mrr10 = [], [], [], [], []
    rec_lists: list[list[int]] = []

    for q_tid, rel_set in benchmark["queries"].items():
        if q_tid not in id_to_idx:
            continue
        q_idx = id_to_idx[q_tid]
        rec_idxs, _ = model.recommend_similar_indices(q_idx, top_n=10)
        rec_idx_list = [int(i) for i in rec_idxs]
        rec_ids = [model.item_ids[i] for i in rec_idx_list]
        rec_lists.append(rec_idx_list)
        p10.append(precision_at_k(rec_ids, rel_set, 10))
        r10.append(recall_at_k(rec_ids, rel_set, 10))
        hr10.append(hit_rate_at_k(rec_ids, rel_set, 10))
        ndcg10.append(ndcg_at_k(rec_ids, rel_set, 10))
        mrr10.append(reciprocal_rank(rec_ids, rel_set, 10))

    latencies_ms: list[float] = []
    for q_idx in latency_indices:
        t0 = time.perf_counter()
        model.recommend_similar_indices(q_idx, top_n=10)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "dir_precision@10": round(float(np.mean(p10)), 4),
        "dir_recall@10": round(float(np.mean(r10)), 4),
        "dir_hit_rate@10": round(float(np.mean(hr10)), 4),
        "dir_ndcg@10": round(float(np.mean(ndcg10)), 4),
        "dir_mrr@10": round(float(np.mean(mrr10)), 4),
        "catalog_coverage@10": round(catalog_coverage(rec_lists, n_items), 4),
        "latency_mean_ms": round(float(np.mean(latencies_ms)), 3),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "fit_time_sec": round(float(model.fit_time_sec), 4),
        "matrix_memory_mb": round(float(model.memory_mb), 4),
    }


def _save_artifact_size_mb(obj: Any, path: Path) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path, compress=3)
    return round(path.stat().st_size / (1024 * 1024), 4)


def export_comparison(manifest, metrics_dir, comp_dir, pres_dir):
    """Keep both entry-point CSVs consistent and tasks explicitly labelled."""
    proxy = pd.DataFrame(manifest["movielens_models"]).assign(task="series_proxy")
    tables = [proxy]
    if manifest.get("ratings"):
        ratings = pd.DataFrame(manifest["ratings"]["test"]).assign(task="ratings_test")
        ratings["track"] = "Held-out user ratings"
        ratings["model_id"] = ratings.model_name
        ratings["primary_metric_name"] = "ndcg@10 (ratings)"
        ratings["primary_metric_value"] = ratings["ndcg@10"]
        ratings["ratings_ndcg@10"] = ratings["ndcg@10"]
        ratings["status"] = np.where(ratings.selected, "SELECTED (Production)", "Evaluated")
        tables.insert(0, ratings)
    merged = pd.concat(tables, ignore_index=True, sort=False)
    merged.insert(0, "task", merged.pop("task"))
    merged.to_csv(metrics_dir / "model_metrics.csv", index=False)
    proxy.to_csv(comp_dir / "series_proxy.csv", index=False)
    for dest in (comp_dir, pres_dir, pres_dir / "13_model_comparison"):
        merged.to_csv(dest / "model_comparison.csv", index=False)


def run_full_experiments(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute feature selection, hyperparameter tuning, model comparison, and artifact export."""
    cfg = cfg or load_config()
    ensure_dirs(cfg)
    seed = int(cfg["project"]["random_seed"])
    set_global_seed(seed)

    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    comp_dir = resolve_path(cfg["paths"]["model_comparison_dir"])
    pres_dir = resolve_path(cfg["paths"]["presentation_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    vec_dir = resolve_path(cfg["paths"]["vectorizers_dir"])
    idx_dir = resolve_path(cfg["paths"]["indexes_dir"])

    discovery = discover_datasets(cfg)
    tracker = ExperimentTracker("cinematch_v2_benchmark", cfg["paths"]["experiments_dir"])
    prep = json.loads((processed_dir / "manifest.json").read_text())
    if prep["sha256"] != {k: f["fingerprint"] for k, f in discovery["files"].items() if f["exists"]}:
        raise ValueError("Raw files changed. Run preprocessing before training.")
    for name in ["movies_processed.parquet", "credits_processed.parquet"]:
        if name not in prep["files_written"]:
            raise FileNotFoundError(f"Both movies.csv and credits.csv are required. Missing {name}")
    (pres_dir / "14_best_model_selection").mkdir(exist_ok=True)
    ratings_results = run_rating_experiments(cfg, prep, tracker) if "ratings_rows" in prep else None

    movies_df = pd.read_parquet(processed_dir / "movies_processed.parquet")
    credits_df = pd.read_parquet(processed_dir / "credits_processed.parquet")
    ml_fp = discovery["files"]["movielens_movies"]["fingerprint"] or "unknown"
    cr_fp = discovery["files"]["tmdb_credits"]["fingerprint"] or "unknown"

    rng = np.random.default_rng(seed)
    n_movies = len(movies_df)
    cov_n = min(int(cfg["evaluation"]["coverage_sample_size"]), n_movies)
    lat_n = min(int(cfg["evaluation"]["latency_sample_size"]), n_movies)
    coverage_indices = sorted(rng.choice(n_movies, size=cov_n, replace=False).tolist())
    latency_indices = rng.choice(n_movies, size=lat_n, replace=False).tolist()
    tune_indices = rng.choice(np.setdiff1d(np.arange(n_movies), coverage_indices), size=cov_n, replace=False).tolist()
    movie_ids = movies_df["movieId"].astype(int).tolist()

    validation_bench, franchise_bench = split_franchises(build_franchise_proxy_benchmark(movies_df), seed)
    logger.info(
        "Built franchise proxy benchmark: %d series, %d query movies",
        franchise_bench["n_franchises"], franchise_bench["n_queries"],
    )

    # ── 1. FEATURE SELECTION ABLATION (movies.csv) ─────────────────────────────
    logger.info("Running feature selection ablation on movies.csv...")
    feature_modes = [
        ("genres_only", False),
        ("title_only", True),
        ("title_genres", True),
        ("title_genres_decade", True),
        ("weighted_title_genres_decade", True),
    ]
    feat_rows: list[dict[str, Any]] = []
    for fmode, uses_title in feature_modes:
        docs = build_movie_feature_corpus(movies_df, mode=fmode, genre_weight=2, title_weight=1, decade_weight=1)
        m = TFIDFRecommender(
            max_features=10000, min_df=1, max_df=0.90, ngram_range=(1, 2), sublinear_tf=True, uses_title_tokens=uses_title
        ).fit(movie_ids, docs)
        res = evaluate_item_model_on_movies(m, movies_df, validation_bench, tune_indices, latency_indices)
        tracker.log_run("ablation_" + fmode, m.params, res, ml_fp, "movies.csv", m.fit_time_sec,
                        seed, ["reports/presentation_assets/feature_selection_comparison.csv"], "Validation proxy")
        feat_rows.append({
            "feature_set": fmode,
            "uses_title_tokens": uses_title,
            "vocab_size": m.params["vocab_size"],
            "nnz": m.params["nnz"],
            **res,
            "observation": (
                "Pure genre baseline; no lexical title advantage, high genre alignment, low diversity."
                if fmode == "genres_only"
                else "Strong series/sequel recall via title tokens, but ignores genre & era alignment."
                if fmode == "title_only"
                else "Combines lexical title signal with genre consistency."
                if fmode == "title_genres"
                else "Adds era/decade coherence while keeping strong retrieval quality."
                if fmode == "title_genres_decade"
                else "Upweights genres (2x) for balanced semantic + era + series recommendations."
            ),
        })
    feat_df = pd.DataFrame(feat_rows)
    feat_df.to_csv(pres_dir / "feature_selection_comparison.csv", index=False)
    feat_sub_dir = pres_dir / "08_feature_selection"
    feat_sub_dir.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(feat_sub_dir / "feature_selection_comparison.csv", index=False)

    # ── 2. HYPERPARAMETER TUNING (TF-IDF & LSA) ────────────────────────────────
    logger.info("Running TF-IDF hyperparameter tuning...")
    weighted_docs = build_movie_feature_corpus(
        movies_df, mode="weighted_title_genres_decade", genre_weight=2, title_weight=1, decade_weight=1
    )
    tfidf_grid = [
        {"max_features": 5000, "min_df": 1, "max_df": 0.90, "ngram_range": (1, 1), "sublinear_tf": True, "stop_words": None},
        {"max_features": 10000, "min_df": 1, "max_df": 0.90, "ngram_range": (1, 2), "sublinear_tf": True, "stop_words": None},
        {"max_features": 10000, "min_df": 1, "max_df": 0.90, "ngram_range": (1, 2), "sublinear_tf": False, "stop_words": None},
        {"max_features": 10000, "min_df": 1, "max_df": 0.90, "ngram_range": (1, 2), "sublinear_tf": True, "stop_words": "english"},
        {"max_features": 15000, "min_df": 2, "max_df": 0.85, "ngram_range": (1, 2), "sublinear_tf": True, "stop_words": None},
        {"max_features": 20000, "min_df": 1, "max_df": 0.90, "ngram_range": (1, 2), "sublinear_tf": True, "stop_words": None},
    ]
    tune_rows: list[dict[str, Any]] = []
    best_tfidf_cfg = tfidf_grid[0]
    best_tfidf_score = -1.0
    for idx_g, gcfg in enumerate(tfidf_grid, start=1):
        m = TFIDFRecommender(**gcfg, uses_title_tokens=True).fit(movie_ids, weighted_docs)
        res = evaluate_item_model_on_movies(m, movies_df, validation_bench, tune_indices, latency_indices)
        # Balanced selection score: 0.55 * franchise_ndcg@10 + 0.30 * genre_jaccard_align@10 + 0.15 * decade_align@10
        sel_score = 0.55 * res["franchise_ndcg@10"] + 0.30 * res["genre_jaccard_align@10"] + 0.15 * res["decade_align@10"]
        row = {
            "config_id": f"tfidf_{idx_g}",
            "max_features": gcfg["max_features"],
            "min_df": gcfg["min_df"],
            "max_df": gcfg["max_df"],
            "ngram_range": str(gcfg["ngram_range"]),
            "sublinear_tf": gcfg["sublinear_tf"],
            "stop_words": str(gcfg["stop_words"]),
            "vocab_size": m.params["vocab_size"],
            "balanced_selection_score": round(sel_score, 4),
            **res,
        }
        tracker.log_run("validation_tfidf_" + str(idx_g), m.params, res, ml_fp, "movies.csv", m.fit_time_sec,
                        seed, ["reports/model_comparison/tfidf_tuning.csv"], "Validation proxy")
        tune_rows.append(row)
        if sel_score > best_tfidf_score:
            best_tfidf_score = sel_score
            best_tfidf_cfg = gcfg

    tune_df = pd.DataFrame(tune_rows)
    tune_df.to_csv(comp_dir / "tfidf_tuning.csv", index=False)
    tune_pres_dir = pres_dir / "11_hyperparameter_tuning"
    tune_pres_dir.mkdir(parents=True, exist_ok=True)
    tune_df.to_csv(tune_pres_dir / "tfidf_tuning.csv", index=False)

    # LSA n_components tuning
    logger.info("Running LSA TruncatedSVD component tuning...")
    lsa_rows: list[dict[str, Any]] = []
    best_lsa_k = 100
    best_lsa_score = -1.0
    for n_comp in (32, 64, 100, 150):
        m = LSAContentRecommender(
            n_components=n_comp, max_features=best_tfidf_cfg["max_features"],
            min_df=best_tfidf_cfg["min_df"], max_df=best_tfidf_cfg["max_df"],
            ngram_range=best_tfidf_cfg["ngram_range"], random_state=seed,
        ).fit(movie_ids, weighted_docs)
        res = evaluate_item_model_on_movies(m, movies_df, validation_bench, tune_indices, latency_indices)
        sel_score = 0.55 * res["franchise_ndcg@10"] + 0.30 * res["genre_jaccard_align@10"] + 0.15 * res["decade_align@10"]
        tracker.log_run("validation_lsa_" + str(n_comp), m.params, res, ml_fp, "movies.csv", m.fit_time_sec,
                        seed, ["reports/model_comparison/lsa_tuning.csv"], "Validation proxy")
        lsa_rows.append({
            "n_components": n_comp,
            "explained_variance_ratio_sum": m.params["explained_variance_ratio_sum"],
            "balanced_selection_score": round(sel_score, 4),
            **res,
        })
        if sel_score > best_lsa_score:
            best_lsa_score = sel_score
            best_lsa_k = n_comp
    lsa_df = pd.DataFrame(lsa_rows)
    lsa_df.to_csv(comp_dir / "lsa_tuning.csv", index=False)
    lsa_df.to_csv(tune_pres_dir / "lsa_tuning.csv", index=False)

    # ── 3. FULL MODEL COMPARISON (movies.csv) ──────────────────────────────────
    logger.info("Training & evaluating all MovieLens catalog models...")
    genres_docs = build_movie_feature_corpus(movies_df, mode="genres_only")

    m_base = CatalogBaselineRecommender(mode="auto").fit(movie_ids, metadata_df=movies_df)
    m_bow_g = BoWRecommender(max_features=100, ngram_range=(1, 1), uses_title_tokens=False).fit(movie_ids, genres_docs)
    m_tfidf_g = TFIDFRecommender(max_features=100, ngram_range=(1, 1), uses_title_tokens=False).fit(movie_ids, genres_docs)
    m_bow_w = BoWRecommender(
        max_features=best_tfidf_cfg["max_features"],
        min_df=best_tfidf_cfg["min_df"],
        max_df=best_tfidf_cfg["max_df"],
        ngram_range=best_tfidf_cfg["ngram_range"],
        uses_title_tokens=True,
    ).fit(movie_ids, weighted_docs)
    m_tfidf_w = TFIDFRecommender(**best_tfidf_cfg, uses_title_tokens=True).fit(movie_ids, weighted_docs)
    m_knn_w = SparseKNNRecommender(
        n_neighbors=21,
        max_features=best_tfidf_cfg["max_features"],
        min_df=best_tfidf_cfg["min_df"],
        max_df=best_tfidf_cfg["max_df"],
        ngram_range=best_tfidf_cfg["ngram_range"],
        sublinear_tf=best_tfidf_cfg["sublinear_tf"],
        uses_title_tokens=True,
    ).fit(movie_ids, weighted_docs)
    m_lsa_w = LSAContentRecommender(
        n_components=best_lsa_k,
        max_features=best_tfidf_cfg["max_features"],
        min_df=best_tfidf_cfg["min_df"],
        max_df=best_tfidf_cfg["max_df"],
        ngram_range=best_tfidf_cfg["ngram_range"],
        random_state=seed,
        uses_title_tokens=True,
    ).fit(movie_ids, weighted_docs)

    # Verify ranking equivalence between TF-IDF Cosine and Sparse Cosine KNN
    overlaps = []
    for q_idx in latency_indices:
        a_idx, _ = m_tfidf_w.recommend_similar_indices(q_idx, top_n=10)
        b_idx, _ = m_knn_w.recommend_similar_indices(q_idx, top_n=10)
        overlaps.append(list_overlap_ratio(a_idx.tolist(), b_idx.tolist()))
    tfidf_knn_overlap = round(float(np.mean(overlaps)), 4)
    logger.info("Empirical top-10 set overlap (TF-IDF Cosine vs Sparse Cosine KNN): %.4f", tfidf_knn_overlap)

    # Save winning production artifacts & measure real artifact sizes
    art_base_mb = _save_artifact_size_mb(m_base, models_dir / "catalog_baseline.joblib")
    art_bow_g_mb = _save_artifact_size_mb(m_bow_g, models_dir / "bow_genres.joblib")
    art_tfidf_g_mb = _save_artifact_size_mb(m_tfidf_g, models_dir / "tfidf_genres.joblib")
    art_bow_w_mb = _save_artifact_size_mb(m_bow_w, models_dir / "bow_weighted.joblib")
    art_tfidf_w_mb = _save_artifact_size_mb(m_tfidf_w, models_dir / "tfidf_weighted.joblib")
    art_knn_w_mb = _save_artifact_size_mb(m_knn_w, models_dir / "tfidf_knn_weighted.joblib")
    art_lsa_w_mb = _save_artifact_size_mb(m_lsa_w, models_dir / "tfidf_lsa_weighted.joblib")
    # Save vectorizer separately for clean MLOps inspection
    joblib.dump(m_tfidf_w.vectorizer, vec_dir / "tfidf_vectorizer_selected.joblib", compress=3)

    model_specs = [
        ("Catalog Baseline (Recency+Genre)", "metadata_recency", m_base, art_base_mb, False,
         "Simple, instant cold-start fallback", "Non-personalized; ignores query movie content", "Fallback Baseline"),
        ("BoW + Cosine (Genres Only)", "genres_only", m_bow_g, art_bow_g_mb, False,
         "Zero title leakage; fast & interpretable", "No distinction between same-genre movies; high ties", "Evaluated"),
        ("TF-IDF + Cosine (Genres Only)", "genres_only", m_tfidf_g, art_tfidf_g_mb, False,
         "Downweights common genres (Drama/Comedy)", "Limited to 19 genres; coarse similarity", "Evaluated"),
        ("BoW + Cosine (Weighted Content)", "weighted_title_genres_decade", m_bow_w, art_bow_w_mb, True,
         "Simple lexical counts; captures franchise names", "Common words over-weighted vs TF-IDF", "Evaluated"),
        ("TF-IDF + Cosine (Weighted Content)", "weighted_title_genres_decade", m_tfidf_w, art_tfidf_w_mb, True,
         "Best balance of series recall, genre/era coherence, speed & explainability", "Lexical title, genre and era signals only", "Evaluated"),
        ("Sparse Cosine KNN (Weighted Content)", "weighted_title_genres_decade", m_knn_w, art_knn_w_mb, True,
         "Standard sklearn API; equivalent rankings to TF-IDF Cosine", "Slightly higher query overhead than direct linear_kernel", "Evaluated (Equivalence Check)"),
        ("TF-IDF + LSA/SVD (Dense Semantic)", "weighted_title_genres_decade", m_lsa_w, art_lsa_w_mb, True,
         "Compact dense vectors; captures latent genre-decade co-occurrence", "Lower exact franchise recall vs sparse TF-IDF; higher RAM than sparse", "Evaluated"),
    ]

    filenames = ["catalog_baseline", "bow_genres", "tfidf_genres", "bow_weighted",
                 "tfidf_weighted", "tfidf_knn_weighted", "tfidf_lsa_weighted"]
    validation_scores = {}
    for key, spec in zip(filenames, model_specs):
        metrics = evaluate_item_model_on_movies(spec[2], movies_df, validation_bench, tune_indices, latency_indices)
        validation_scores[key] = round(0.55 * metrics["franchise_ndcg@10"] +
                                       0.30 * metrics["genre_jaccard_align@10"] +
                                       0.15 * metrics["decade_align@10"], 6)
    # KNN uses the same representation, so only direct cosine enters selection.
    selected_key = max((k for k in filenames if k != "tfidf_knn_weighted"), key=validation_scores.get)
    comparison_rows: list[dict[str, Any]] = []
    for label, fset, model_obj, art_mb, uses_title, pros, cons, status in model_specs:
        key = filenames[len(comparison_rows)]
        status = "SELECTED (Production)" if key == selected_key else status
        res = evaluate_item_model_on_movies(model_obj, movies_df, franchise_bench, coverage_indices, latency_indices)
        row = {
            "model_name": label,
            "model_id": key,
            "validation_score": validation_scores[key],
            "track": "MovieLens movies.csv (9,742 movies)",
            "feature_representation": fset,
            "uses_title_tokens": uses_title,
            "primary_metric_name": "franchise_mrr@10 (proxy)",
            "primary_metric_value": res["franchise_mrr@10"],
            "precision@5": res["franchise_precision@5"],
            "precision@10": res["franchise_precision@10"],
            "recall@5": res["franchise_recall@5"],
            "recall@10": res["franchise_recall@10"],
            "ndcg@5": res["franchise_ndcg@5"],
            "ndcg@10": res["franchise_ndcg@10"],
            "hit_rate@5": res["franchise_hit_rate@5"],
            "hit_rate@10": res["franchise_hit_rate@10"],
            "mrr@10": res["franchise_mrr@10"],
            "genre_jaccard_align@10": res["genre_jaccard_align@10"],
            "decade_align@10": res["decade_align@10"],
            "catalog_coverage@10": res["catalog_coverage@10"],
            "intra_list_diversity@10": res["intra_list_diversity@10"],
            "latency_mean_ms": res["latency_mean_ms"],
            "latency_p95_ms": res["latency_p95_ms"],
            "fit_time_sec": res["fit_time_sec"],
            "matrix_memory_mb": res["matrix_memory_mb"],
            "artifact_size_mb": art_mb,
            "ratings_ndcg@10": "N/A",
            "rmse": "N/A",
            "mae": "N/A",
            "advantages": pros,
            "limitations": cons,
            "status": status,
        }
        comparison_rows.append(row)
        tracker.log_run(
            model_name=model_obj.name + f"_{fset}",
            params=model_obj.params,
            metrics=res,
            dataset_fingerprint=ml_fp,
            dataset_name="movies.csv (9,742 MovieLens)",
            duration_sec=res["fit_time_sec"],
            seed=seed,
            artifacts=[f"artifacts/models/{key}.joblib"],
            notes=status,
        )

    # ── 4. CREDITS.CSV REAL TRACK (45,432 TMDB movies, ZERO title leakage!) ────
    logger.info("Running TMDB credits.csv (45,432 movies) experiments...")
    cr_ids = credits_df["tmdb_id"].astype(int).tolist()
    cr_bench = build_credits_director_benchmark(
        credits_df, sample_size=int(cfg["evaluation"]["credits_eval_sample_size"]), seed=seed
    )
    cr_lat_idxs = [credits_df.index[credits_df["tmdb_id"] == q][0] for q in list(cr_bench["queries"].keys())[:100]]
    cr_cast_docs = build_credits_feature_corpus(credits_df, mode="cast_only")
    cr_full_docs = build_credits_feature_corpus(credits_df, mode="weighted_cast_director_crew")

    m_cr_cast = TFIDFRecommender(
        max_features=25000, min_df=2, max_df=0.85, ngram_range=(1, 1), sublinear_tf=True, uses_title_tokens=False
    ).fit(cr_ids, cr_cast_docs)
    m_cr_tfidf = TFIDFRecommender(
        max_features=25000, min_df=2, max_df=0.85, ngram_range=(1, 1), sublinear_tf=True, uses_title_tokens=False
    ).fit(cr_ids, cr_full_docs)
    m_cr_bow = BoWRecommender(
        max_features=25000, min_df=2, max_df=0.85, ngram_range=(1, 1), uses_title_tokens=False
    ).fit(cr_ids, cr_full_docs)

    art_cr_cast_mb = _save_artifact_size_mb(m_cr_cast, models_dir / "credits_tfidf_cast_only.joblib")
    art_cr_tfidf_mb = _save_artifact_size_mb(m_cr_tfidf, models_dir / "credits_tfidf_full.joblib")
    art_cr_bow_mb = _save_artifact_size_mb(m_cr_bow, models_dir / "credits_bow_full.joblib")

    credits_rows: list[dict[str, Any]] = []
    for label, fset, cmodel, art_mb, leak_free_note in [
        ("Credits TF-IDF (Cast Only -> Director Eval)", "cast_only", m_cr_cast, art_cr_cast_mb,
         "STRICT cross-field: director NOT in input vector"),
        ("Credits BoW (Cast+Director+Crew)", "weighted_cast_director_crew", m_cr_bow, art_cr_bow_mb,
         "Includes director tokens (direct collaboration index)"),
        ("Credits TF-IDF (Cast+Director+Crew)", "weighted_cast_director_crew", m_cr_tfidf, art_cr_tfidf_mb,
         "Includes director tokens (direct collaboration index)"),
    ]:
        cres = evaluate_credits_model(cmodel, credits_df, cr_bench, cr_lat_idxs)
        credits_rows.append({
            "model_name": label,
            "track": "TMDB credits.csv (45,432 movies)",
            "feature_representation": fset,
            "evaluation_note": leak_free_note,
            **cres,
            "artifact_size_mb": art_mb,
        })
        artifact = {m_cr_cast: "credits_tfidf_cast_only", m_cr_bow: "credits_bow_full",
                    m_cr_tfidf: "credits_tfidf_full"}[cmodel]
        tracker.log_run(
            model_name=f"credits_{cmodel.name}_{fset}",
            params=cmodel.params,
            metrics=cres,
            dataset_fingerprint=cr_fp,
            dataset_name="credits.csv (45,432 TMDB)",
            duration_sec=cres["fit_time_sec"],
            seed=seed,
            artifacts=[f"artifacts/models/{artifact}.joblib"],
            notes=leak_free_note,
        )

    credits_comp_df = pd.DataFrame(credits_rows)
    credits_comp_df.to_csv(comp_dir / "credits_model_comparison.csv", index=False)

    # Append honest N/A rows for models requiring missing datasets or optional weights
    unavailable_rows = [
        {
            "model_name": "Sentence-Transformers (Semantic Embeddings)",
            "model_id": "sentence_transformers",
            "track": "Optional / Deferred",
            "feature_representation": "Dense pretrained text embeddings",
            "uses_title_tokens": False,
            "primary_metric_name": "N/A",
            "primary_metric_value": "N/A",
            "precision@5": "N/A", "precision@10": "N/A", "recall@5": "N/A", "recall@10": "N/A",
            "ndcg@5": "N/A", "ndcg@10": "N/A", "hit_rate@5": "N/A", "hit_rate@10": "N/A", "mrr@10": "N/A",
            "genre_jaccard_align@10": "N/A", "decade_align@10": "N/A",
            "catalog_coverage@10": "N/A", "intra_list_diversity@10": "N/A",
            "latency_mean_ms": "N/A", "latency_p95_ms": "N/A",
            "fit_time_sec": "N/A", "matrix_memory_mb": "N/A", "artifact_size_mb": "N/A",
            "ratings_ndcg@10": "N/A", "rmse": "N/A", "mae": "N/A",
            "advantages": "Captures contextual meaning beyond lexical tokens",
            "limitations": "Pretrained transformer deferred for CPU budget. LSA evaluated separately.",
            "status": "Not Executed (Optional)",
        },
    ]
    if ratings_results is None:
        unavailable_rows.append(dict(model_name="Ratings models", track="User profiles", primary_metric_value="N/A",
                                     limitations="Missing rating interactions", status="Awaiting data"))
    comp_pres_dir = pres_dir / "13_model_comparison"
    comp_pres_dir.mkdir(parents=True, exist_ok=True)
    credits_comp_df.to_csv(comp_pres_dir / "credits_model_comparison.csv", index=False)

    # ── 5. QUALITATIVE CASE STUDIES ────────────────────────────────────────────
    seed_queries = [
        "Toy Story (1995)",
        "Matrix, The (1999)",
        "Inception (2010)",
        "Godfather, The (1972)",
        "Dark Knight, The (2008)",
        "Spirited Away (Sen to Chihiro no kamikakushi) (2001)",
        "Pulp Fiction (1994)",
        "Shawshank Redemption, The (1994)",
    ]
    id_to_row = movies_df.set_index("movieId")
    case_studies: list[dict[str, Any]] = []
    for raw_t in seed_queries:
        matches = movies_df[movies_df["title_raw"] == raw_t]
        if matches.empty:
            continue
        q_mid = int(matches.iloc[0]["movieId"])
        q_row = id_to_row.loc[q_mid]
        q_idx = m_tfidf_w.id_to_idx[q_mid]

        recs_tfidf = []
        for mid, score in m_tfidf_w.recommend_similar(q_mid, top_n=5):
            r = id_to_row.loc[mid]
            r_idx = m_tfidf_w.id_to_idx[mid]
            shared = m_tfidf_w.get_shared_terms(q_idx, r_idx, max_terms=4)
            recs_tfidf.append({
                "movieId": mid,
                "display_title": str(r["display_title"]),
                "genres": list(r["genres_list"]),
                "cosine_similarity": round(score, 4),
                "shared_terms": [t for t, _ in shared],
            })

        recs_genre = []
        for mid, score in m_tfidf_g.recommend_similar(q_mid, top_n=5):
            r = id_to_row.loc[mid]
            recs_genre.append({
                "movieId": mid,
                "display_title": str(r["display_title"]),
                "genres": list(r["genres_list"]),
                "cosine_similarity": round(score, 4),
            })

        case_studies.append({
            "query_movieId": q_mid,
            "query_title": str(q_row["display_title"]),
            "query_genres": list(q_row["genres_list"]),
            "tfidf_weighted_top5": recs_tfidf,
            "tfidf_genres_only_top5": recs_genre,
        })

    with (comp_dir / "case_studies.json").open("w", encoding="utf-8") as fh:
        json.dump(case_studies, fh, indent=2)

    # ── 6. PERSIST MODEL METADATA & METRICS JSON ───────────────────────────────
    selected_row = comparison_rows[filenames.index(selected_key)]
    selected_model = model_specs[filenames.index(selected_key)][2]
    manifest = {
        "ratings": ratings_results,
        "run_batch": tracker.batch_id,
        "preprocessing": prep,
        "project": cfg["project"]["name"],
        "version": cfg["project"]["version"],
        "random_seed": seed,
        "dataset_mode": discovery["mode"],
        "datasets_used": {
            "movies_csv": {"rows": int(len(movies_df)), "fingerprint": ml_fp},
            "credits_csv": {"rows": int(len(credits_df)), "fingerprint": cr_fp},
        },
        "missing_kaggle_files": discovery["missing_kaggle_files"],
        "selected_production_model": {
            "movie_recommender": selected_row["model_name"],
            "model_key": selected_key,
            "artifact_path": f"artifacts/models/{selected_key}.joblib",
            "personalization": ratings_results["selected"] if ratings_results else None,
            "validation_scores": validation_scores,
            "vectorizer_path": "artifacts/vectorizers/tfidf_vectorizer_selected.joblib",
            "feature_mode": selected_row["feature_representation"],
            "hyperparameters": selected_model.params,
            "tfidf_knn_top10_overlap": tfidf_knn_overlap,
        },
        "selected_credits_model": {
            "credits_recommender": "Credits TF-IDF (Cast+Director+Crew)",
            "artifact_path": "artifacts/models/credits_tfidf_full.joblib",
            "cast_only_eval_artifact": "artifacts/models/credits_tfidf_cast_only.joblib",
        },
        "evaluation_protocol": {
            "movies_proxy_benchmark": {
                "name": franchise_bench["name"],
                "n_franchises": franchise_bench["n_franchises"],
                "n_queries": franchise_bench["n_queries"],
                "validation_series": list(validation_bench["groups"]),
                "validation_queries": validation_bench["n_queries"],
                "test_series": list(franchise_bench["groups"]),
                "description": franchise_bench["description"],
            },
            "credits_proxy_benchmark": {
                "name": cr_bench["name"],
                "n_eligible_queries": cr_bench["n_eligible_queries"],
                "n_sampled_queries": cr_bench["n_sampled_queries"],
                "description": cr_bench["description"],
            },
            "coverage_sample_size": cov_n,
            "latency_sample_size": lat_n,
            "ratings_evaluation_available": ratings_results is not None,
        },
        "movielens_models": comparison_rows,
        "credits_models": credits_rows,
        "unavailable_models": unavailable_rows,
        "best_lsa_n_components": best_lsa_k,
        "case_studies_count": len(case_studies),
    }

    export_comparison(manifest, metrics_dir, comp_dir, pres_dir)
    with (metrics_dir / "model_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    with (idx_dir / "production_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest["selected_production_model"], fh, indent=2)
    with (pres_dir / "14_best_model_selection" / "selected_model_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest["selected_production_model"], fh, indent=2)

    logger.info("Full benchmark suite complete! Metrics saved to %s", metrics_dir)
    return manifest
