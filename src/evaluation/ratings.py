"""Tune on validation, freeze choices, then refit finalists and evaluate once on test."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from src.evaluation.metrics import (catalog_coverage, hit_rate_at_k, intra_list_diversity_jaccard,
                                    mae, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank, rmse)
from src.evaluation.splits import chronological_rating_split
from src.models.profile import ProfileRanker
from src.utils.config import get_project_root, resolve_path


def ranking_cases(fit, holdout, threshold):
    """Construct one profile per eligible user and the shared warm-item candidate universe."""
    known = set(fit.movieId)
    positives = holdout[(holdout.rating >= threshold) & holdout.movieId.isin(known)]
    truth = positives.groupby("userId").movieId.agg(set).to_dict()
    cases = []
    for uid, history in fit.groupby("userId"):
        if uid in truth:
            profile = dict(zip(history.movieId, history.rating))
            if set(profile) & truth[uid]:
                raise ValueError("Repeated pair across train and holdout")
            cases.append((uid, profile, truth[uid]))
    if not cases:
        raise ValueError("No warm users with held-out relevant items")
    return cases


def evaluate_ranker(model, cases, genre_sets, holdout):
    observations, lists, latency = [], [], []
    for uid, history, relevant in cases:
        start = perf_counter()
        recs = [mid for mid, _ in model.recommend(history, user_id=uid)]
        latency.append((perf_counter() - start) * 1000)
        if len(set(recs)) != len(recs) or set(recs).intersection(history):
            raise ValueError("Duplicate or seen recommendation")
        lists.append(recs)
        row = {}
        for k in (5, 10):
            for label, metric in (("precision", precision_at_k), ("recall", recall_at_k),
                                  ("ndcg", ndcg_at_k), ("hit_rate", hit_rate_at_k),
                                  ("mrr", reciprocal_rank)):
                row[f"{label}@{k}"] = metric(recs, relevant, k)
        row["intra_list_diversity@10"] = intra_list_diversity_jaccard([genre_sets[m] for m in recs])
        observations.append(row)
    results = pd.DataFrame(observations).mean().round(8).to_dict()
    results.update({
        "catalog_coverage@10": round(catalog_coverage(lists, len(model.item_ids)), 6),
        "latency_mean_ms": round(float(np.mean(latency)), 4),
        "latency_p95_ms": round(float(np.percentile(latency, 95)), 4),
        "fit_time_sec": round(model.fit_time_sec, 5),
        "matrix_memory_mb": round(model.memory_mb, 4),
        "ranking_users": len(cases), "candidates_before_exclusions": len(model.item_ids)
    })
    if model.kind == "svd":
        pred = [model.index.predict_rating(r.userId, r.movieId) for r in holdout.itertuples()]
        results.update(rmse=round(rmse(holdout.rating, pred), 6),
                       mae=round(mae(holdout.rating, pred), 6), prediction_count=len(pred))
    return results


def configurations(rich):
    yield "popularity", {}
    yield "item_cf", {}
    for neighbors in (10, 30, 60, 100):
        yield "user_cf", {"neighbors": neighbors}
    for factors in (12, 32, 64):
        yield "svd", {"factors": factors}
    base = dict(features="basic", genre_weight=2, vocab=10000, ngram=1)
    yield "bow", base
    yield "tfidf", base
    if rich:
        for features in ("plot", "people", "rich", "language"):
            yield "tfidf", dict(base, features=features)
        base = dict(base, features="rich")
    for weight in (1, 4):
        yield "tfidf", dict(base, genre_weight=weight)
    for vocab, ngram in ((5000, 1), (20000, 1), (10000, 2)):
        yield "tfidf", dict(base, vocab=vocab, ngram=ngram)
    yield "bow", base if rich else dict(base, ngram=2)
    for n in (32, 96):
        yield "lsa", dict(base, components=n)


def run_rating_experiments(cfg, prep, tracker):
    paths = {k: resolve_path(v) for k, v in cfg["paths"].items()}
    root = paths["processed_dir"]
    ratings = pd.read_parquet(root / "ratings.parquet")
    catalog = pd.read_parquet(root / ("catalog.parquet" if "linked_movies" in prep else "movies_processed.parquet"))
    rich = {"overview", "keywords_list", "top_cast", "directors"}.issubset(catalog)
    genre_sets = {m: set(g) for m, g in zip(catalog.movieId, catalog.genres_list)}
    seed = cfg["project"]["random_seed"]
    opts = cfg["models"]["collaborative"]
    ratios = cfg["evaluation"]["split_ratios"]
    threshold = opts["relevance_threshold"]
    train, val, test = chronological_rating_split(ratings, ratios["train"], ratios["val"], opts["min_user_ratings"])
    validation = ranking_cases(train, val, threshold)
    train_val = pd.concat([train, val], ignore_index=True)
    stats = {"train": len(train), "validation": len(val), "test": len(test),
             "validation_users": len(validation), "threshold": threshold,
             "train_items": train.movieId.nunique(), "train_val_items": train_val.movieId.nunique(),
             "validation_cold_events": int((~val.movieId.isin(train.movieId)).sum()),
             "test_cold_events": int((~test.movieId.isin(train_val.movieId)).sum())}
    leaderboard, finalists, best = [], [], {}
    output = paths["model_comparison_dir"]
    presentation = paths["presentation_dir"]
    versions = prep["sha256"]
    fingerprint = versions["ratings_small" if "ratings_small" in versions else "ratings_full"]

    def log(model, metrics, split, artifact):
        tracker.log_run(f"{split}_{model.kind}", {**model.params, "split": split, "versions": versions,
                        "ratios": ratios, "threshold": threshold}, metrics, fingerprint,
                        prep["ratings_source"], metrics["fit_time_sec"], seed,
                        [str(artifact.relative_to(get_project_root()))], notes="Warm-item ranking")

    def validate(model):
        result = evaluate_ranker(model, validation, genre_sets, val)
        row = {"model_name": model.kind, "parameters": json.dumps(model.params), **result}
        leaderboard.append(row)
        if model.kind not in best or result["ndcg@10"] > best[model.kind][0]:
            best[model.kind] = result["ndcg@10"], model
        log(model, result, "validation", output / "ratings_tuning.csv")

    for kind, params in configurations(rich):
        validate(ProfileRanker(kind, **params).fit(train, catalog, seed))
    cf_key = max(("item_cf", "user_cf", "svd"), key=lambda k: best[k][0])
    content_key = max(("tfidf", "bow", "lsa"), key=lambda k: best[k][0])
    for alpha in cfg["models"]["hybrid"]["alpha_candidates"]:
        if 0 < alpha < 1:
            validate(ProfileRanker.hybrid(best[cf_key][1], best[content_key][1], alpha))

    # Freeze every family winner and the deployment decision before consulting test labels.
    winner = max(best, key=lambda k: best[k][0])
    choices = {k: (score, model.params) for k, (score, model) in best.items()}
    del best
    tuning = pd.DataFrame(leaderboard)
    tuning.to_csv(output / "ratings_tuning.csv", index=False)
    (presentation / "11_hyperparameter_tuning").mkdir(exist_ok=True)
    tuning.to_csv(presentation / "11_hyperparameter_tuning/ratings_tuning.csv", index=False)

    cases = ranking_cases(train_val, test, threshold)
    stats["test_users"] = len(cases)
    aggregates = train_val.groupby("movieId").rating.agg(["mean", "size"]).reset_index()
    aggregates.to_parquet(root / "discovery_ratings.parquet", index=False)
    fitted = {}
    for kind, (score, params) in choices.items():
        if kind == "hybrid":
            model = ProfileRanker.hybrid(fitted[cf_key], fitted[content_key], params["alpha"])
        else:
            model = ProfileRanker(kind, **params).fit(train_val, catalog, seed)
        if kind in (cf_key, content_key):
            fitted[kind] = model
        path = paths["models_dir"] / f"profile_{kind}.joblib"
        joblib.dump(model, path, compress=3)
        result = evaluate_ranker(model, cases, genre_sets, test)
        result["artifact_size_mb"] = round(path.stat().st_size / 2**20, 4)
        log(model, result, "test", path)
        finalists.append(dict(model_name=kind, parameters=json.dumps(params), validation_ndcg=score,
                              selected=kind == winner, **result))

    table = pd.DataFrame(finalists)
    for dest in (output, paths["metrics_dir"], presentation / "13_model_comparison",
                 presentation / "10_model_training_results"):
        dest.mkdir(exist_ok=True)
        table.to_csv(dest / "ratings_comparison.csv", index=False)
    selected = {"model": winner, "params": choices[winner][1], "validation_ndcg@10": choices[winner][0],
                "artifact_path": f"artifacts/models/profile_{winner}.joblib",
                "selection": "Highest validation NDCG@10. Refit on train + validation."}
    return {"protocol": stats, "selected": selected, "test": finalists}
