"""Comprehensive automated test suite for CineMatch v2.

NOTE: Small synthetic fixtures are used ONLY for unit testing collaborative filtering,
hybrid fusion, and edge cases — never mixed with real experimental reports.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.data.parsers import (
    clean_movielens_title,
    extract_crew_summary,
    extract_directors,
    extract_top_cast,
    extract_year_from_title,
    safe_parse_list,
    split_genres_pipe,
)
from src.data.preprocessing import preprocess_movielens_movies, preprocess_tmdb_credits
from src.data.validation import check_id_space_compatibility, validate_movielens_movies
from src.evaluation.metrics import (
    catalog_coverage,
    hit_rate_at_k,
    intra_list_diversity_jaccard,
    mae,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    rmse,
)
from src.evaluation.splits import chronological_rating_split
from src.features.engineering import build_credits_feature_corpus, build_movie_feature_corpus
from src.models.collaborative import ItemBasedCF, SVDMatrixFactorizationCF, UserBasedCF
from src.models.content_bow import BoWRecommender
from src.models.content_knn import SparseKNNRecommender
from src.models.content_tfidf import TFIDFRecommender
from src.models.hybrid import HybridRecommender


# ── 1. SAFE PARSING TESTS ─────────────────────────────────────────────────────
def test_safe_parse_list_valid_and_malformed():
    assert len(safe_parse_list("[{'name': 'Tom Hanks', 'order': 0}]")) == 1
    assert safe_parse_list('[{"name": "Toy Story"}]')[0]["name"] == "Toy Story"
    assert safe_parse_list("[]") == []
    assert safe_parse_list(None) == []
    assert safe_parse_list(float("nan")) == []
    assert safe_parse_list("not valid {{{ python") == []
    # Ensure arbitrary code strings are NOT executed
    assert safe_parse_list("__import__('os').system('echo pwned')") == []


def test_cast_and_director_extraction():
    cast_raw = "[{'name': 'Second Actor', 'order': 2}, {'name': 'Lead Actor', 'order': 0}, {'name': 'Lead Actor', 'order': 1}]"
    assert extract_top_cast(cast_raw, top_n=2) == ["Lead Actor", "Second Actor"]
    crew_raw = "[{'name': 'John Lasseter', 'job': 'Director'}, {'name': 'Andrew Stanton', 'job': 'Screenplay'}]"
    assert extract_directors(crew_raw) == ["John Lasseter"]
    summary = extract_crew_summary(crew_raw)
    assert summary["directors"] == ["John Lasseter"]
    assert summary["writers"] == ["Andrew Stanton"]
    assert summary["crew_count"] == 2


def test_title_year_and_genre_parsing():
    assert extract_year_from_title("Matrix, The (1999)") == 1999
    assert extract_year_from_title("No Year Movie") is None
    assert clean_movielens_title("Matrix, The (1999)") == "The Matrix"
    assert clean_movielens_title("Toy Story (1995)") == "Toy Story"
    assert split_genres_pipe("Action|Sci-Fi|Thriller") == ["Action", "Sci-Fi", "Thriller"]
    assert split_genres_pipe("(no genres listed)") == []


# ── 2. PREPROCESSING, DUPLICATES & ID-COLLISION TESTS ─────────────────────────
def test_preprocessing_handles_duplicate_titles_and_no_genre():
    raw = pd.DataFrame({
        "movieId": [1, 838, 26958, 999],
        "title": ["Toy Story (1995)", "Emma (1996)", "Emma (1996)", "Mystery Film"],
        "genres": ["Animation|Comedy", "Comedy|Drama", "Drama|Romance", "(no genres listed)"],
    })
    proc, summary = preprocess_movielens_movies(raw)
    assert len(proc) == 4
    assert int(proc["has_duplicate_title"].sum()) == 2
    assert proc.loc[proc["movieId"] == 999, "has_genres"].iloc[0] == False
    assert proc.loc[proc["movieId"] == 838, "unique_label"].iloc[0] != proc.loc[proc["movieId"] == 26958, "unique_label"].iloc[0]
    assert validate_movielens_movies(raw)["duplicate_titles"] == 1
    assert len(summary) >= 4


def test_credits_deduplication_keeps_richest_payload():
    raw = pd.DataFrame({
        "id": ["862", "862", "11"],
        "cast": ["[]", "[{'name': 'Tom Hanks', 'order': 0}]", "[{'name': 'Mark Hamill', 'order': 0}]"],
        "crew": ["[]", "[{'name': 'John Lasseter', 'job': 'Director'}]", "[{'name': 'George Lucas', 'job': 'Director'}]"],
    })
    proc, _ = preprocess_tmdb_credits(raw)
    assert len(proc) == 2
    ts = proc.loc[proc["tmdb_id"] == 862].iloc[0]
    assert ts["top_cast"] == ["Tom Hanks"]
    assert ts["directors"] == ["John Lasseter"]


def test_id_collision_guard():
    ml = pd.DataFrame({"movieId": [1, 2, 11], "title": ["Toy Story", "Jumanji", "American President"], "genres": ["A", "B", "C"]})
    cr = pd.DataFrame({"id": ["2", "11", "862"], "cast": ["[]", "[]", "[]"], "crew": ["[]", "[]", "[]"]})
    chk = check_id_space_compatibility(ml, cr)
    assert chk["safe_to_join_directly"] is False
    assert chk["coincidental_integer_overlap"] == 2


# ── 3. FEATURE ENGINEERING & CONTENT MODELS ───────────────────────────────────
def test_content_models_exclude_self_and_handle_ties():
    df = pd.DataFrame({
        "movieId": [10, 20, 30, 40],
        "title_clean": ["Toy Story", "Toy Story 2", "Identical Action", "Identical Action Clone"],
        "genres_list": [["Animation", "Comedy"], ["Animation", "Comedy"], ["Action"], ["Action"]],
        "decade": ["1990s", "1990s", "2000s", "2000s"],
    })
    docs = build_movie_feature_corpus(df, mode="weighted_title_genres_decade")
    ids = df["movieId"].tolist()

    for model in (
        TFIDFRecommender(ngram_range=(1, 2)).fit(ids, docs),
        BoWRecommender(ngram_range=(1, 2)).fit(ids, docs),
        SparseKNNRecommender(n_neighbors=4, ngram_range=(1, 2)).fit(ids, docs),
    ):
        recs = model.recommend_similar(10, top_n=3)
        rec_ids = [mid for mid, _ in recs]
        assert 10 not in rec_ids
        assert rec_ids[0] == 20
        assert model.recommend_similar(999999, top_n=3) == []


def test_credits_feature_corpus_preserves_entity_identity():
    df = pd.DataFrame({
        "top_cast": [["Tom Hanks", "Tim Allen"]],
        "directors": [["John Lasseter"]],
        "writers": [["Andrew Stanton"]],
        "producers": [["Bonnie Arnold"]],
        "composers": [["Randy Newman"]],
        "cinematographers": [[]],
    })
    doc = build_credits_feature_corpus(df, mode="weighted_cast_director_crew")[0]
    assert "cast_tomhanks" in doc
    assert "dir_johnlasseter" in doc


# ── 4. METRICS MATH TESTS ─────────────────────────────────────────────────────
def test_metrics_calculations():
    assert math.isclose(precision_at_k([1, 2, 3, 4], {2, 4, 6}, 4), 0.5)
    assert math.isclose(recall_at_k([1, 2, 3, 4], {2, 4, 6}, 4), 2 / 3)
    assert math.isclose(hit_rate_at_k([1, 2, 3], {3}, 3), 1.0)
    assert math.isclose(hit_rate_at_k([1, 2, 3], {9}, 3), 0.0)
    assert math.isclose(reciprocal_rank([1, 2, 3], {2, 3}, 3), 0.5)
    assert math.isclose(ndcg_at_k([1, 2, 3], {1, 2}, 3), 1.0)
    assert math.isclose(rmse([3.0, 5.0], [3.0, 3.0]), math.sqrt(2.0))
    assert math.isclose(mae([3.0, 5.0], [2.0, 3.0]), 1.5)
    assert math.isclose(catalog_coverage([[1, 2], [2, 3]], 10), 0.3)
    assert math.isclose(intra_list_diversity_jaccard([{"Action"}, {"Comedy"}]), 1.0)
    assert math.isclose(intra_list_diversity_jaccard([{"Action"}, {"Action"}]), 0.0)


# ── 5. SYNTHETIC FIXTURE TESTS: CF, HYBRID & CHRONOLOGICAL SPLIT ──────────────
def _synthetic_ratings() -> pd.DataFrame:
    """Tiny synthetic ratings matrix strictly for unit testing CF/Hybrid code paths."""
    rows = [
        (1, 10, 5.0, 100), (1, 20, 4.5, 200), (1, 30, 1.0, 300), (1, 40, 4.0, 400), (1, 50, 4.5, 500),
        (2, 10, 5.0, 110), (2, 20, 5.0, 210), (2, 40, 4.5, 310), (2, 60, 4.0, 410), (2, 70, 2.0, 510),
        (3, 30, 5.0, 120), (3, 70, 4.5, 220), (3, 80, 4.0, 320), (3, 10, 1.5, 420), (3, 20, 1.0, 520),
        (4, 10, 4.5, 130), (4, 20, 4.0, 230), (4, 60, 4.5, 330), (4, 50, 4.0, 430), (4, 30, 2.0, 530),
    ]
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


def test_chronological_split_no_future_leakage():
    ratings = _synthetic_ratings()
    tr, va, te = chronological_rating_split(ratings, train_ratio=0.6, val_ratio=0.2, min_user_ratings=5)
    assert len(tr) + len(va) + len(te) == len(ratings)
    for uid in ratings["userId"].unique():
        t_max = tr[tr["userId"] == uid]["timestamp"].max()
        v_min = va[va["userId"] == uid]["timestamp"].min()
        e_min = te[te["userId"] == uid]["timestamp"].min()
        assert t_max < v_min < e_min


def test_cf_and_hybrid_on_synthetic_fixture():
    ratings = _synthetic_ratings()
    item_cf = ItemBasedCF().fit(ratings)
    user_cf = UserBasedCF(n_neighbors=3).fit(ratings)
    svd_cf = SVDMatrixFactorizationCF(n_factors=2, random_state=42).fit(ratings)

    seen_u1 = {10, 20, 30, 40, 50}
    for m in (item_cf, user_cf, svd_cf):
        recs = m.recommend_for_user(1, top_n=3, exclude_seen=True)
        assert len(recs) > 0
        assert all(mid not in seen_u1 for mid, _ in recs)
    assert 0.5 <= svd_cf.predict_rating(1, 60) <= 5.0

    # Content + Hybrid
    content_df = pd.DataFrame({
        "movieId": [10, 20, 30, 40, 50, 60, 70, 80],
        "title_clean": ["Space A", "Space B", "Horror A", "Space C", "SciFi D", "Space E", "Horror B", "Horror C"],
        "genres_list": [["Sci-Fi"], ["Sci-Fi"], ["Horror"], ["Sci-Fi"], ["Sci-Fi"], ["Sci-Fi"], ["Horror"], ["Horror"]],
        "decade": ["2000s"] * 8,
    })
    cb = TFIDFRecommender().fit(content_df["movieId"].tolist(), build_movie_feature_corpus(content_df, "title_genres"))
    hyb = HybridRecommender(cf_model=svd_cf, content_model=cb, alpha=0.6, fusion_method="weighted")
    recs_h = hyb.recommend(user_id=1, liked_item_ids=[10, 20], top_n=3)
    assert len(recs_h) == 3
    assert hyb.recommend(user_id=999, liked_item_ids=[10], top_n=3)  # Cold-start user -> CB fallback


# ── 6. REAL ARTIFACTS & FASTAPI INTEGRATION TESTS ─────────────────────────────
def test_api_endpoints_real_artifacts():
    from pathlib import Path
    if not Path("artifacts/models/tfidf_weighted.joblib").exists():
        pytest.skip("Artifacts not yet built; run scripts/run_experiments.py first.")

    from fastapi.testclient import TestClient
    from app.backend.main import app

    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["movielens_movies"] == 9742

    r_genres = client.get("/genres")
    assert r_genres.status_code == 200
    assert all(g["genre"] != "(no genres listed)" for g in r_genres.json())

    r_search = client.get("/movies/search", params={"q": "Toy Story"})
    assert r_search.status_code == 200
    assert len(r_search.json()) >= 1
    ts_id = r_search.json()[0]["movieId"]

    r_rec = client.get(f"/recommendations/{ts_id}", params={"top_n": 5})
    assert r_rec.status_code == 200
    rec_ids = [item["movieId"] for item in r_rec.json()["recommendations"]]
    assert ts_id not in rec_ids
    assert len(rec_ids) == 5

    r_404 = client.get("/movies/999999999")
    assert r_404.status_code == 404

    r_pers = client.post("/recommendations/personalized", json={"liked_movie_ids": [], "top_n": 5})
    assert r_pers.status_code == 200
    assert r_pers.json()["strategy"] == "cold_start_catalog_fallback"

    r_metrics = client.get("/models/metrics")
    assert r_metrics.status_code == 200
    assert "selected_production_model" in r_metrics.json()
