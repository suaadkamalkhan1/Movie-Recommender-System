"""Model Performance Dashboard page pulling 100% real saved experiment outputs."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.frontend.ui_helpers import esc, render_kpi
from src.recommendation.service import RecommendationService
from src.utils.config import resolve_path


def render_performance_dashboard(svc: RecommendationService) -> None:
    st.markdown(
        "<div class='cm-hero'>"
        "<div class='cm-hero-eyebrow'>Academic Evaluation & MLOps</div>"
        "<h1 class='cm-hero-title'>Model Performance Dashboard</h1>"
        "<p class='cm-hero-sub'>Compare validation and test outcomes, inspect run parameters and review separate retrieval tasks.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    stats = svc.get_stats()
    manifest = svc.get_metrics()
    if not manifest:
        st.error("Experiment metrics not found. Run `python scripts/run_experiments.py` first.")
        return

    ratings = manifest.get("ratings")
    runs = sorted(resolve_path("experiments").joinpath(manifest["run_batch"]).glob("*.json"))
    if ratings:
        selected = next(r for r in ratings["test"] if r["selected"])
        values = [(selected["model_name"].upper(), "Validation winner"),
                  (f"{selected['ndcg@10']:.4f}", "Test NDCG @ 10"),
                  (f"{selected['hit_rate@10']:.1%}", "Test hit rate @ 10"),
                  (str(len(runs)), "Experiment records")]
        for column, (value, label) in zip(st.columns(4), values):
            with column:
                render_kpi(value, label)
    tab_rank, tab_runs, tab_models, tab_features, tab_tuning, tab_credits, tab_clean = st.tabs([
        "Ratings", "Experiments", "Series proxy", "Features", "Tuning", "Credits", "Preprocessing"
    ])
    with tab_rank:
        if ratings:
            df = pd.DataFrame(ratings["test"]).sort_values("validation_ndcg", ascending=False)
            protocol = ratings["protocol"]
            st.subheader("Predicting unseen favorites")
            st.caption(f"Chronological per user · {protocol['test_users']} eligible test users · "
                       f"{protocol['train_val_items']:,} fitted movies before seen-item exclusions · "
                       f"relevance ≥ {protocol['threshold']} stars")
            chart = go.Figure()
            for key, label, color in [("validation_ndcg", "Validation", "#7988ae"), ("ndcg@10", "Test", "#edbd50")]:
                chart.add_bar(x=df.model_name, y=df[key], name=label, marker_color=color)
            chart.update_layout(yaxis_title="NDCG @ 10", height=335, margin=dict(t=15,b=10),
                                legend=dict(orientation="h", y=1.16))
            st.plotly_chart(chart, width="stretch")
            st.dataframe(df.drop(columns=["parameters"]), hide_index=True, width="stretch")
            st.caption("RMSE and MAE apply only to SVD explicit star predictions. Coverage uses the fitted catalog.")
            st.json(ratings["selected"], expanded=True)
        else:
            st.info("No rating benchmark available for this dataset.")
    with tab_runs:
        st.subheader("Experiment log")
        st.caption("Batch " + manifest["run_batch"])
        if runs:
            records = [json.loads(path.read_text()) for path in runs]
            st.dataframe(pd.DataFrame(records)[["model_name", "duration_sec", "dataset_name", "run_id", "notes"]],
                         hide_index=True, width="stretch")
            idx = st.selectbox("Inspect a run", range(len(records)),
                               format_func=lambda i: records[i]["model_name"] + " · " + records[i]["run_id"])
            st.json(records[idx])
    with tab_tuning:
        if ratings:
            st.subheader("Ratings validation grid")
            grid = pd.read_csv(resolve_path("reports/model_comparison/ratings_tuning.csv"))
            st.dataframe(grid[["model_name", "ndcg@10", "hit_rate@10", "parameters", "fit_time_sec"]],
                         width="stretch", hide_index=True)
    with tab_models:
        mdf = pd.DataFrame(manifest["movielens_models"])
        st.markdown("#### Retrieval on held-out series")
        st.caption("Title matching benefits from lexical overlap. KNN is a retrieval check on the same TF-IDF vectors.")
        show_cols = [
            "model_name", "feature_representation", "uses_title_tokens",
            "mrr@10", "ndcg@10", "hit_rate@10", "genre_jaccard_align@10",
            "catalog_coverage@10", "intra_list_diversity@10",
            "latency_mean_ms", "matrix_memory_mb", "status",
        ]
        st.dataframe(mdf[show_cols], width="stretch", hide_index=True)

        col_l, col_r = st.columns(2)
        with col_l:
            fig1 = go.Figure()
            fig1.add_trace(go.Bar(name="MRR@10 (proxy)", x=mdf["model_name"], y=mdf["mrr@10"], marker_color="#f5c518"))
            fig1.add_trace(go.Bar(name="NDCG@10 (proxy)", x=mdf["model_name"], y=mdf["ndcg@10"], marker_color="#2dd4bf"))
            fig1.update_layout(
                title="Franchise-Series Proxy Ranking",
                barmode="group", template="plotly_dark",
                paper_bgcolor="#12121a", plot_bgcolor="#12121a",
                yaxis_range=[0, 1.05], height=390,
                xaxis_tickangle=-25,
            )
            st.plotly_chart(fig1, width="stretch")

        with col_r:
            fig2 = px.scatter(
                mdf, x="latency_mean_ms", y="genre_jaccard_align@10",
                size="catalog_coverage@10", color="status",
                hover_name="model_name",
                title="Latency vs Genre Alignment (Bubble = Coverage)",
                template="plotly_dark",
            )
            fig2.update_layout(paper_bgcolor="#12121a", plot_bgcolor="#12121a", height=390)
            st.plotly_chart(fig2, width="stretch")

        if manifest.get("unavailable_models"):
            st.markdown("#### Deferred / Awaiting-Data Models (Transparent Status)")
            udf = pd.DataFrame(manifest["unavailable_models"])
            st.dataframe(udf[["model_name", "track", "primary_metric_value", "limitations", "status"]], width="stretch", hide_index=True)

        st.markdown("#### Selected Production Model")
        st.json(manifest.get("selected_production_model", {}))

    with tab_features:
        fpath = resolve_path("reports/presentation_assets/feature_selection_comparison.csv")
        if fpath.exists():
            fdf = pd.read_csv(fpath)
            st.dataframe(fdf[[
                "feature_set", "uses_title_tokens", "vocab_size",
                "franchise_mrr@10", "franchise_ndcg@10", "genre_jaccard_align@10",
                "decade_align@10", "catalog_coverage@10", "intra_list_diversity@10", "observation",
            ]], width="stretch", hide_index=True)
            fig_f = go.Figure()
            for col_name, color in [
                ("franchise_mrr@10", "#f5c518"),
                ("genre_jaccard_align@10", "#2dd4bf"),
                ("intra_list_diversity@10", "#a78bfa"),
            ]:
                fig_f.add_trace(go.Bar(name=col_name, x=fdf["feature_set"], y=fdf[col_name], marker_color=color))
            fig_f.update_layout(
                barmode="group", template="plotly_dark",
                paper_bgcolor="#12121a", plot_bgcolor="#12121a",
                title="Feature Set Ablation Results", height=390,
            )
            st.plotly_chart(fig_f, width="stretch")

    with tab_tuning:
        tpath = resolve_path("reports/model_comparison/tfidf_tuning.csv")
        lpath = resolve_path("reports/model_comparison/lsa_tuning.csv")
        if tpath.exists():
            st.markdown("#### TF-IDF Hyperparameter Search")
            tdf = pd.read_csv(tpath)
            st.dataframe(tdf[[
                "config_id", "max_features", "min_df", "max_df", "ngram_range",
                "sublinear_tf", "stop_words", "vocab_size",
                "balanced_selection_score", "franchise_ndcg@10", "genre_jaccard_align@10", "latency_mean_ms",
            ]], width="stretch", hide_index=True)
        if lpath.exists():
            st.markdown("#### LSA / TruncatedSVD Component Search")
            st.dataframe(pd.read_csv(lpath), width="stretch", hide_index=True)

    with tab_credits:
        if manifest.get("credits_models"):
            cdf = pd.DataFrame(manifest["credits_models"])
            st.markdown(f"#### TMDB cast and crew · {stats['tmdb_credits_unique']:,} unique films")
            st.caption("Notice the Cast-Only row evaluates a strict zero-leakage cross-field task: predicting shared directors when director names are excluded from the input.")
            st.dataframe(cdf, width="stretch", hide_index=True)
            fig_c = go.Figure()
            fig_c.add_trace(go.Bar(name="Director Hit@10", x=cdf["model_name"], y=cdf["dir_hit_rate@10"], marker_color="#2dd4bf"))
            fig_c.add_trace(go.Bar(name="Director MRR@10", x=cdf["model_name"], y=cdf["dir_mrr@10"], marker_color="#f5c518"))
            fig_c.update_layout(
                barmode="group", template="plotly_dark",
                paper_bgcolor="#12121a", plot_bgcolor="#12121a",
                yaxis_range=[0, 1.05], height=370,
            )
            st.plotly_chart(fig_c, width="stretch")

    with tab_clean:
        if svc.cleaning_summary:
            st.markdown("#### Verified Data Cleaning Summary")
            st.dataframe(pd.DataFrame(svc.cleaning_summary), width="stretch", hide_index=True)
        val_path = resolve_path("data/interim/dataset_validation_report.json")
        if val_path.exists():
            st.markdown("#### ID-Space Compatibility Check")
            vdata = json.loads(val_path.read_text(encoding="utf-8"))
            if "id_compatibility_check" in vdata:
                st.json(vdata["id_compatibility_check"])


def render_data_dashboard(svc: RecommendationService) -> None:
    stats = svc.get_stats()
    st.markdown("<div class='cm-hero'><div class='cm-hero-eyebrow'>Catalog research</div>"
                "<h1 class='cm-hero-title'>Dataset analysis</h1>"
                "<p class='cm-hero-sub'>Explore release patterns, rating activity and the people behind the films.</p></div>",
                unsafe_allow_html=True)
    values = [(stats["movielens_movies"], "Titles"), (stats["linked_movies"], "Verified links"),
              (stats["ratings"], "Ratings"), (stats["rating_users"], "Users")]
    for col, (n, label) in zip(st.columns(4), values):
        with col:
            render_kpi(f"{n:,}", label)
    catalog, feedback, people, audit = st.tabs(["Catalog", "Ratings", "Cast & directors", "Data quality"])
    with catalog:
        genres = pd.DataFrame(svc.list_genres()).sort_values("count")
        st.plotly_chart(px.bar(genres, x="count", y="genre", orientation="h",
                               color_discrete_sequence=["#edbd50"], title="Films by genre"), width="stretch")
        st.caption("A single film can appear in several genre counts.")
        st.subheader("Released by year")
        st.bar_chart(svc.movies_df.release_year.value_counts().sort_index(), color="#47b8ad")
    with feedback:
        if stats["ratings"]:
            r = pd.read_parquet(resolve_path("data/processed/ratings.parquet"))
            sparsity = 1 - len(r) / (r.userId.nunique() * r.movieId.nunique())
            st.metric("Empty cells in the user × rated movie matrix", f"{sparsity:.2%}")
            st.caption("EDA includes all partitions. The recommendation indexes exclude test interactions.")
            st.bar_chart(r.rating.value_counts().sort_index(), color="#edbd50")
            st.dataframe(r.groupby("userId").size().describe().rename("Ratings per user"))
        else:
            st.info("Ratings unavailable.")
    with people:
        if svc.credits_df is not None:
            for col, label in (("top_cast", "Top-five billing appearances"), ("directors", "Directing credits")):
                st.subheader(label)
                st.bar_chart(svc.credits_df[col].explode().value_counts().head(12), horizontal=True)
    with audit:
        st.dataframe(pd.DataFrame(svc.cleaning_summary), hide_index=True)
        st.json(svc.prep)
