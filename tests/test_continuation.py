"""Pipeline, selection, serving and UI regressions using fixtures and real saved models."""
import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.backend.main import app, get_service
from src.data.integration import clean_ratings, integrate_catalog
from src.data.preprocessing import preprocess_tmdb_credits
from src.evaluation.ratings import evaluate_ranker, ranking_cases
from src.evaluation.splits import chronological_rating_split, split_franchises
from src.features.engineering import build_profile_corpus
from src.utils.tracking import ExperimentTracker

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
MODELS = ROOT / "artifacts/models"
real = pytest.mark.skipif(not (MODELS / "profile_hybrid.joblib").exists(), reason="Run the full pipeline first")


def test_imdb_agreement_and_ambiguous_ids():
    movies = pd.DataFrame(dict(movieId=[1, 2, 862]))
    links = pd.DataFrame(dict(movieId=[1, 2], imdbId=[114709, 42], tmdbId=[862, 11]))
    meta = pd.DataFrame(dict(tmdb_id=[862, 11], imdb_id=["tt0114709", "tt0000077"]))
    catalog = integrate_catalog(movies, links, meta)
    assert catalog.tmdb_id.iloc[0] == 862
    assert catalog.tmdb_id.iloc[1:].isna().all()
    with pytest.raises(ValueError, match="Ambiguous"):
        integrate_catalog(movies, pd.concat([links, links.assign(tmdbId=7)]), meta)


def test_earliest_valid_rating_and_catalog():
    raw = pd.DataFrame({"userId": [2, 2, 2, 2, 3.5, 4], "movieId": [1, 1, 5, 2, 1, 1],
                        "rating": [2, 4, 3, 1.1, 3, 6], "timestamp": [200, 100, 101, 90, 50, 501]})
    actual = clean_ratings(raw, [1, 2])
    assert actual.values.tolist() == [[2, 1, 4, 100]]


def test_json_cast_count_is_not_limited_to_top_five():
    raw = pd.DataFrame({"id": [4], "cast": [json.dumps([dict(name=str(i)) for i in range(7)])], "crew": ["[]"]})
    result, _ = preprocess_tmdb_credits(raw)
    assert len(result.top_cast.iloc[0]) == 5
    assert result.cast_count.iloc[0] == 7


def test_equal_timestamps_stay_together_and_short_histories_remain_in_train():
    df = pd.DataFrame({"userId": [1]*10 + [2]*7, "timestamp": [1,2,3,4,5,6,6,6,6,7] + [5]*7})
    tr, va, te = chronological_rating_split(df)
    assert len(tr[tr.userId == 2]) == 7
    assert tr[tr.userId == 1].timestamp.max() < va.timestamp.min()
    assert va.timestamp.max() < te.timestamp.min()
    assert len(tr) + len(va) + len(te) == len(df)


def test_ranking_universe():
    fit = pd.DataFrame(dict(userId=[1,2],movieId=[1,2],rating=[1,4]))
    future = pd.DataFrame(dict(userId=[1,1,2],movieId=[2,3,1],rating=[4,5,2]))
    assert ranking_cases(fit, future, 4) == [(1, {1:1}, {2})]
    with pytest.raises(ValueError, match="Repeated"):
        ranking_cases(fit, fit, 4)


def test_franchise_split_disjoint():
    val, test = split_franchises({"groups":{"a":[1,2],"b":[3,4]}, "queries":{i:set() for i in range(1,5)}})
    assert not set(val["queries"]) & set(test["queries"])
    assert val["n_queries"] + test["n_queries"] == 4


def test_rich_features_exclude_rating_aggregates():
    frame = pd.DataFrame([dict(title_clean="A Film", genres_list=["Drama"], decade="1990s",
                               overview="Far away", keywords_list=["lost world"], top_cast=["A B"],
                               directors=["C D"], popularity=42, vote_average=5, vote_count=10)])
    doc = build_profile_corpus(frame,"rich")[0]
    assert all(t in doc for t in ("cast_ab", "dir_cd", "keyword_lostworld", "far away"))
    assert [doc] == build_profile_corpus(frame.assign(vote_average=0,popularity=18,vote_count=0),"rich")


def test_experiment_history_is_append_only(tmp_path):
    for _ in range(2):
        ExperimentTracker("sample", tmp_path).log_run("fit", {}, {"ndcg@10":0.1})
    assert len((tmp_path/"runs.jsonl").read_text().splitlines()) == 2
    assert len(list(tmp_path.glob("*/*.json"))) == 2


@real
def test_real_decision_and_artifact_replay():
    ratings = pd.read_parquet(DATA/"ratings.parquet")
    train, val, test = chronological_rating_split(ratings)
    fit = pd.concat([train, val], ignore_index=True)
    assert set(fit.movieId) == set(pd.read_parquet(DATA/"discovery_ratings.parquet").movieId)
    assert not fit.merge(test, on=["userId", "movieId"]).shape[0]
    svc = get_service()
    result = svc.get_metrics()["ratings"]
    winner = max(result["test"], key=lambda t: t["validation_ndcg"])
    assert winner["selected"] and svc.profile_model.kind == winner["model_name"]
    cases = ranking_cases(fit, test, result["protocol"]["threshold"])
    genres = dict(zip(svc.movies_df.movieId, map(set, svc.movies_df.genres_list)))
    replay = evaluate_ranker(svc.profile_model, cases, genres, test)
    for field in ["ndcg@10", "recall@5", "precision@10", "mrr@10", "hit_rate@10", "catalog_coverage@10"]:
        assert replay[field] == pytest.approx(winner[field], abs=1e-7)
    assert len(svc.profile_model.item_ids) == fit.movieId.nunique()


@real
def test_batch_paths_and_record_counts():
    manifest = get_service().get_metrics()
    batch = ROOT/"experiments"/manifest["run_batch"]
    runs = [json.loads(path.read_text()) for path in batch.glob("*.json")]
    assert len([r for r in runs if r["model_name"].startswith("test_")]) == len(manifest["ratings"]["test"])
    for run in runs:
        assert run["dataset_fingerprint"] and run["artifacts"]
        assert all((ROOT/p).is_file() for p in run["artifacts"])


@real
def test_catalog_routes_filters_and_poster():
    client = TestClient(app)
    assert client.get("/movies/1").json()["poster_url"].endswith("tt0114709/img")
    assert client.get("/movies/1").json()["tmdb_id"] == 862
    assert client.get("/movies/1").json()["directors"] == ["John Lasseter"]
    assert client.get("/movies/193609").json()["poster_url"] is None
    for sort, key in [("popular","rating_count"),("top_rated","rating_mean")]:
        items = client.get("/movies", params={"genre":"Drama","sort_by":sort}).json()["items"]
        assert items and all("Drama" in row["genres"] for row in items)
        values = [row[key] for row in items]
        assert values == sorted(values, reverse=True)
        if sort == "top_rated":
            assert min(row["rating_count"] for row in items) >= 20
    assert client.get("/credits/search?q=Toy%20Story").json()[0]["tmdb_id"] == 862
    assert client.get("/credits/862/recommendations").json()["query_credit"]["title"] == "Toy Story"
    assert client.get("/recommendations/1?model=bogus").status_code == 422
    assert client.get("/recommendations/1?top_n=0").status_code == 422
    assert client.get("/models").json()[0]["is_selected"]


@real
def test_real_profile_and_cold_start():
    client = TestClient(app)
    endpoint = "/recommendations/personalized"
    payload = dict(liked_movie_ids=[1,2571], ratings={"1":5,"2571":1},preferred_genres=["Comedy"])
    data = client.post(endpoint, json=payload).json()
    assert data["strategy"] == "hybrid" and data["recommendations"]
    for movie in data["recommendations"]:
        assert movie["movieId"] not in [1,2571] and "Comedy" in movie["genres"]
        assert movie["ranking_score"] > 0 and "contribute" in movie["explanation"]
    assert client.post(endpoint, json={"ratings":{"1":7}}).status_code == 422
    assert client.post(endpoint, json={"liked_movie_ids":[193609]}).json()["strategy"].startswith("tfidf")
    low = client.post(endpoint, json={"liked_movie_ids":[356],"ratings":{"356":1}}).json()
    assert low["strategy"] == "cold_start_catalog_fallback"
    assert 356 not in {r["movieId"] for r in low["recommendations"]}


@real
def test_streamlit_search_to_profile_and_dashboards():
    app_test = AppTest.from_file(str(ROOT/"app.py"),default_timeout=40).run()
    assert not app_test.exception and not app_test.error
    app_test.text_input[0].set_value("The Matrix").run()
    app_test.button(key="home_sim_2571").click().run()
    assert app_test.radio[0].value == "Movie Details" and app_test.selectbox[0].value == 2571
    app_test.button(key="favorite_2571").click().run()
    for page in app_test.radio[0].options:
        app_test.radio[0].set_value(page).run()
        assert not app_test.exception and not app_test.error
        if page == "Personalized Picks":
            assert any("hybrid" in line.value for line in app_test.markdown)
        if page == "Recommendations":
            assert app_test.selectbox[1].value == 2571
            app_test.text_input[0].set_value("absent_movie_zzz").run()
            app_test.text_input[1].set_value("Toy Story").run()
            assert app_test.selectbox[-1].value == 862
            app_test.button[0].click().run()
            assert app_test.dataframe and not app_test.exception
        if page == "Model Performance":
            assert len(app_test.dataframe) >= 5
