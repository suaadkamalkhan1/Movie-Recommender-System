"""Generate high-resolution EDA, tuning, model comparison, and architecture diagrams.

All figures are generated from REAL processed data and REAL saved experiment results
(zero fabricated values). Saved to reports/figures/ and organized inside
reports/presentation_assets/.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Clean publication-ready styling with crisp legibility for university slides
PALETTE = {
    "gold": "#D4A017",
    "red": "#C82829",
    "navy": "#1E3A5F",
    "teal": "#1F7A8C",
    "slate": "#5C677D",
    "green": "#2E7D32",
    "purple": "#5E35B1",
    "bg": "#FFFFFF",
    "panel": "#F4F6F9",
    "text": "#1B1F24",
    "grid": "#DFE3E8",
}

plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor": PALETTE["bg"],
    "axes.edgecolor": PALETTE["slate"],
    "axes.labelcolor": PALETTE["text"],
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "xtick.color": PALETTE["text"],
    "ytick.color": PALETTE["text"],
    "text.color": PALETTE["text"],
    "font.family": "DejaVu Sans",
    "grid.color": PALETTE["grid"],
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})


def _to_list(val) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
        return [str(x) for x in val]
    return []


def _copy_to_pres(src: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest_dir / src.name)


def _draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#1E3A5F", edgecolor="#1E3A5F", title_color="#FFFFFF", sub_color="#E2E8F0"):
    box = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.6,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=8.0, color=sub_color)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=title_color)


def _draw_arrow(ax, x1, y1, x2, y2, color="#5C677D"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=1.6, color=color),
    )


def generate_eda_charts(movies_df: pd.DataFrame, credits_df: pd.DataFrame, fig_dir: Path, pres_dir: Path) -> None:
    eda_pres = pres_dir / "06_eda_visualizations"
    eda_pres.mkdir(parents=True, exist_ok=True)

    # 1. Genre Distribution
    g_counter = Counter()
    for gs in movies_df["genres_list"].apply(_to_list):
        if gs:
            g_counter.update(gs)
        else:
            g_counter["(Unlisted / No Genre)"] += 1
    g_df = pd.DataFrame(g_counter.most_common(), columns=["genre", "count"]).sort_values("count", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    colors = [PALETTE["red"] if g == "(Unlisted / No Genre)" else PALETTE["navy"] for g in g_df["genre"]]
    bars = ax.barh(g_df["genre"], g_df["count"], color=colors, edgecolor="none")
    for b in bars:
        ax.text(b.get_width() + 45, b.get_y() + b.get_height() / 2, f"{int(b.get_width()):,}", va="center", fontsize=8.5)
    ax.set_title("Movie Distribution by Genre (MovieLens movies.csv, n = 9,742)")
    ax.set_xlabel("Number of Movies (Multi-Label Counts)")
    ax.set_xlim(0, g_df["count"].max() * 1.13)
    ax.grid(axis="x", alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    p = fig_dir / "eda_genre_distribution.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, eda_pres)

    # 2. Movies Released Per Year
    years = movies_df["release_year"].dropna().astype(int).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.fill_between(years.index, years.values, color=PALETTE["teal"], alpha=0.28)
    ax.plot(years.index, years.values, color=PALETTE["navy"], linewidth=2.0)
    peak_y = int(years.idxmax())
    ax.scatter([peak_y], [years.max()], color=PALETTE["red"], zorder=5, s=45)
    ax.annotate(
        f"Peak: {peak_y} ({int(years.max())} movies)",
        xy=(peak_y, years.max()), xytext=(peak_y - 24, years.max() - 18),
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"]), fontsize=9, fontweight="bold", color=PALETTE["red"],
    )
    ax.set_title("Movies Released per Year (MovieLens movies.csv, 1902–2018)")
    ax.set_xlabel("Release Year")
    ax.set_ylabel("Number of Movies")
    ax.grid(True, alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    p = fig_dir / "eda_movies_per_year.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, eda_pres)

    # 3. Genre Count per Movie
    gc = movies_df["genre_count"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(gc.index.astype(str), gc.values, color=PALETTE["gold"], edgecolor=PALETTE["navy"], linewidth=0.5)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 50, f"{int(b.get_height()):,}", ha="center", fontsize=8.5)
    ax.set_title("Number of Genres Assigned per Movie (Multi-Label Cardinality)")
    ax.set_xlabel("Genres per Movie (0 = previously '(no genres listed)')")
    ax.set_ylabel("Number of Movies")
    ax.grid(axis="y", alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    p = fig_dir / "eda_genres_per_movie.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, eda_pres)

    # 4. Top Actors (credits.csv, 45,432 TMDB movies)
    actor_counter = Counter()
    for cs in credits_df["top_cast"].apply(_to_list):
        actor_counter.update(cs)
    top_actors = pd.DataFrame(actor_counter.most_common(15), columns=["actor", "count"]).sort_values("count", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    bars = ax.barh(top_actors["actor"], top_actors["count"], color=PALETTE["teal"])
    for b in bars:
        ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f"{int(b.get_width())}", va="center", fontsize=8.5)
    ax.set_title("Top 15 Most Frequent Top-5 Billed Actors (TMDB credits.csv, n = 45,432)")
    ax.set_xlabel("Number of Movie Appearances (in top-5 billing)")
    ax.set_xlim(0, top_actors["count"].max() * 1.12)
    ax.grid(axis="x", alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    p = fig_dir / "eda_top_actors.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, eda_pres)

    # 5. Top Directors (credits.csv)
    dir_counter = Counter()
    for ds in credits_df["directors"].apply(_to_list):
        dir_counter.update(ds)
    top_dirs = pd.DataFrame(dir_counter.most_common(15), columns=["director", "count"]).sort_values("count", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    bars = ax.barh(top_dirs["director"], top_dirs["count"], color=PALETTE["purple"])
    for b in bars:
        ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{int(b.get_width())}", va="center", fontsize=8.5)
    ax.set_title("Top 15 Most Prolific Directors (TMDB credits.csv, n = 45,432)")
    ax.set_xlabel("Number of Directed Movies")
    ax.set_xlim(0, top_dirs["count"].max() * 1.12)
    ax.grid(axis="x", alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    p = fig_dir / "eda_top_directors.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, eda_pres)

    # 6. Cast & Crew size distributions (long-tail)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    cast_c = credits_df["cast_count"].clip(upper=60)
    crew_c = credits_df["crew_count"].clip(upper=60)
    axes[0].hist(cast_c, bins=30, color=PALETTE["navy"], alpha=0.88, edgecolor="white")
    axes[0].axvline(credits_df["cast_count"].median(), color=PALETTE["red"], linestyle="--", lw=1.6,
                    label=f"Median = {credits_df['cast_count'].median():.0f}")
    axes[0].set_title("Cast Size per Movie (capped at 60)")
    axes[0].set_xlabel("Credited Cast Members")
    axes[0].set_ylabel("Number of Movies")
    axes[0].legend()
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].hist(crew_c, bins=30, color=PALETTE["teal"], alpha=0.88, edgecolor="white")
    axes[1].axvline(credits_df["crew_count"].median(), color=PALETTE["red"], linestyle="--", lw=1.6,
                    label=f"Median = {credits_df['crew_count'].median():.0f}")
    axes[1].set_title("Crew Size per Movie (capped at 60)")
    axes[1].set_xlabel("Credited Crew Members")
    axes[1].legend()
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.suptitle("TMDB credits.csv Long-Tail Cast & Crew Distributions (n = 45,432)", fontsize=13, fontweight="bold")
    p = fig_dir / "eda_credits_cast_crew_dist.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, eda_pres)

    # 7. Data Quality / Missingness summary across both datasets
    issues = pd.DataFrame([
        {"label": "credits.csv: Empty cast", "pct": 100 * (~credits_df["has_cast"]).mean(), "ds": "TMDB credits.csv"},
        {"label": "credits.csv: Missing director", "pct": 100 * (~credits_df["has_director"]).mean(), "ds": "TMDB credits.csv"},
        {"label": "credits.csv: Empty crew", "pct": 100 * (~credits_df["has_crew"]).mean(), "ds": "TMDB credits.csv"},
        {"label": "credits.csv: Duplicate ID rows*", "pct": 100 * (44 / 45476), "ds": "TMDB credits.csv"},
        {"label": "movies.csv: No genres listed", "pct": 100 * (~movies_df["has_genres"]).mean(), "ds": "MovieLens movies.csv"},
        {"label": "movies.csv: Missing release year", "pct": 100 * movies_df["release_year"].isna().mean(), "ds": "MovieLens movies.csv"},
        {"label": "movies.csv: Duplicate title strings", "pct": 100 * movies_df["has_duplicate_title"].mean(), "ds": "MovieLens movies.csv"},
    ]).sort_values("pct", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    b_colors = [PALETTE["teal"] if d == "TMDB credits.csv" else PALETTE["gold"] for d in issues["ds"]]
    bars = ax.barh(issues["label"], issues["pct"], color=b_colors)
    for b in bars:
        ax.text(b.get_width() + 0.08, b.get_y() + b.get_height() / 2, f"{b.get_width():.2f}%", va="center", fontsize=8.5)
    ax.set_title("Missingness & Data Quality Issues Detected (% of Records)")
    ax.set_xlabel("Affected Records (%)")
    ax.set_xlim(0, issues["pct"].max() * 1.18)
    ax.legend(handles=[
        mpatches.Patch(color=PALETTE["teal"], label="TMDB credits.csv"),
        mpatches.Patch(color=PALETTE["gold"], label="MovieLens movies.csv"),
    ], loc="lower right")
    ax.grid(axis="x", alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    p = fig_dir / "eda_missing_and_quality.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, eda_pres)

    # 8. Genre Co-Occurrence Correlation Heatmap
    top_g_names = [g for g, _ in g_counter.most_common(12) if g != "(Unlisted / No Genre)"]
    bin_mat = pd.DataFrame({
        g: movies_df["genres_list"].apply(lambda gs, gg=g: 1 if gg in _to_list(gs) else 0)
        for g in top_g_names
    })
    corr = bin_mat.corr()
    fig, ax = plt.subplots(figsize=(9.5, 7.8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.35, vmax=0.55,
                square=True, linewidths=0.4, cbar_kws={"label": "Pearson Correlation"}, ax=ax)
    ax.set_title("Genre Co-Occurrence Correlation Heatmap (Top 12 Genres)")
    p = fig_dir / "eda_genre_cooccurrence.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, eda_pres)

    # 9. Decade x Top Genre Share Heatmap
    dec_df = movies_df[movies_df["release_year"].notna() & (movies_df["release_year"] >= 1940)].copy()
    dec_rows = []
    for dec, grp in dec_df.groupby("decade"):
        n_dec = len(grp)
        row_d = {"decade": dec}
        for g in top_g_names[:8]:
            row_d[g] = 100.0 * sum(1 for gs in grp["genres_list"] if g in _to_list(gs)) / max(n_dec, 1)
        dec_rows.append(row_d)
    hm_df = pd.DataFrame(dec_rows).sort_values("decade").set_index("decade")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    sns.heatmap(hm_df, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.4,
                cbar_kws={"label": "% of Movies in Decade"}, ax=ax)
    ax.set_title("Genre Prevalence Across Decades (% of Movies, 1940s–2010s)")
    ax.set_ylabel("Decade")
    p = fig_dir / "eda_decade_genre_heatmap.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, eda_pres)


def generate_preprocessing_and_experiment_charts(
    fig_dir: Path,
    pres_dir: Path,
    metrics_dir: Path,
    comp_dir: Path,
) -> None:
    # Preprocessing before/after chart
    pre_pres = pres_dir / "07_preprocessing_summary"
    pre_pres.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    report = json.loads(resolve_path("data/interim/dataset_validation_report.json").read_text())
    prep = json.loads((pre_pres / "preprocessing_manifest.json").read_text())
    stages = [("Movies", "movies_csv", "movies_rows"), ("Credits", "credits_csv", "credits_rows"),
              ("Metadata", "tmdb_metadata", "tmdb_metadata_rows"),
              ("Ratings", "ratings_small" if "ratings_small" in report["validations"] else "ratings_full", "ratings_rows")]
    stages = [item for item in stages if item[2] in prep]
    labels = [name for name, _, _ in stages]
    before = [report["validations"][source]["rows"] for _, source, _ in stages]
    after = [prep[key] for _, _, key in stages]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, before, w, label="Raw Input Count", color=PALETTE["slate"])
    b2 = ax.bar(x + w / 2, after, w, label="After Cleaning / Validated", color=PALETTE["teal"])
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 500, f"{int(b.get_height()):,}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Record Count")
    ax.set_title("Preprocessing Summary: Before vs. After Validation & Deduplication")
    ax.legend()
    ax.grid(axis="y", alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    p = fig_dir / "preprocessing_before_after.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, pre_pres)

    # Feature selection comparison chart
    feat_csv = pres_dir / "feature_selection_comparison.csv"
    if feat_csv.exists():
        fdf = pd.read_csv(feat_csv)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        x = np.arange(len(fdf))
        w = 0.26
        axes[0].bar(x - w, fdf["franchise_mrr@10"], w, label="Franchise MRR@10 (proxy)", color=PALETTE["navy"])
        axes[0].bar(x, fdf["franchise_ndcg@10"], w, label="Franchise NDCG@10 (proxy)", color=PALETTE["gold"])
        axes[0].bar(x + w, fdf["genre_jaccard_align@10"], w, label="Genre Jaccard Align@10", color=PALETTE["teal"])
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([s.replace("_", "\n") for s in fdf["feature_set"]], fontsize=8)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_title("Feature Ablation: Proxy Relevance & Genre Alignment")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", alpha=0.6)
        axes[0].spines[["top", "right"]].set_visible(False)

        axes[1].bar(x - w / 2, fdf["catalog_coverage@10"], w, label="Catalog Coverage@10", color=PALETTE["green"])
        axes[1].bar(x + w / 2, fdf["intra_list_diversity@10"], w, label="Intra-List Diversity@10", color=PALETTE["purple"])
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([s.replace("_", "\n") for s in fdf["feature_set"]], fontsize=8)
        axes[1].set_ylim(0, 1.0)
        axes[1].set_title("Feature Ablation: Coverage & Diversity Trade-off")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.6)
        axes[1].spines[["top", "right"]].set_visible(False)

        fig.suptitle("Feature Selection Comparison (TF-IDF on MovieLens movies.csv)", fontsize=13, fontweight="bold")
        p = fig_dir / "feature_selection_comparison.png"
        fig.savefig(p); plt.close(fig); _copy_to_pres(p, pres_dir / "08_feature_selection")

    # Hyperparameter tuning TF-IDF
    tune_csv = comp_dir / "tfidf_tuning.csv"
    if tune_csv.exists():
        tdf = pd.read_csv(tune_csv, keep_default_na=False)
        fig, ax1 = plt.subplots(figsize=(10.5, 4.8))
        x = np.arange(len(tdf))
        bars = ax1.bar(x, tdf["balanced_selection_score"], color=PALETTE["navy"], width=0.52, label="Balanced Selection Score")
        best_i = int(tdf["balanced_selection_score"].idxmax())
        bars[best_i].set_color(PALETTE["gold"])
        for i, b in enumerate(bars):
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.3f}", ha="center", fontsize=8.5, fontweight="bold" if i == best_i else "normal")
        tick_labels = [f"{r['config_id']}\nmax={r['max_features']}\n{r['ngram_range']}, sw={r['stop_words']}" for _, r in tdf.iterrows()]
        ax1.set_xticks(x); ax1.set_xticklabels(tick_labels, fontsize=7.8)
        ax1.set_ylabel("Balanced Proxy Score (0.55 NDCG + 0.30 Genre + 0.15 Decade)")
        ax1.set_ylim(0, max(tdf["balanced_selection_score"].max() * 1.18, 0.5))
        ax1.set_title("TF-IDF Hyperparameter Tuning Results (Gold = Selected Configuration)")
        ax1.grid(axis="y", alpha=0.6)
        ax1.spines[["top", "right"]].set_visible(False)
        p = fig_dir / "hyperparameter_tuning_tfidf.png"
        fig.savefig(p); plt.close(fig); _copy_to_pres(p, pres_dir / "11_hyperparameter_tuning")

    # Hyperparameter tuning LSA
    lsa_csv = comp_dir / "lsa_tuning.csv"
    if lsa_csv.exists():
        ldf = pd.read_csv(lsa_csv)
        fig, ax1 = plt.subplots(figsize=(8.8, 4.4))
        ax1.plot(ldf["n_components"], ldf["balanced_selection_score"], marker="o", lw=2.2, color=PALETTE["navy"], label="Balanced Selection Score")
        ax1.set_xlabel("TruncatedSVD Components (n_components)")
        ax1.set_ylabel("Balanced Proxy Score", color=PALETTE["navy"])
        ax2 = ax1.twinx()
        ax2.plot(ldf["n_components"], ldf["explained_variance_ratio_sum"], marker="s", linestyle="--", lw=2.0, color=PALETTE["red"], label="Explained Variance Ratio")
        ax2.set_ylabel("Cumulative Explained Variance Ratio", color=PALETTE["red"])
        ax1.set_title("LSA / TruncatedSVD Dimensionality Tuning")
        ax1.grid(True, alpha=0.5)
        lines = ax1.get_lines() + ax2.get_lines()
        ax1.legend(lines, [l.get_label() for l in lines], loc="lower right")
        p = fig_dir / "hyperparameter_tuning_lsa.png"
        fig.savefig(p); plt.close(fig); _copy_to_pres(p, pres_dir / "11_hyperparameter_tuning")

    # Main Model Comparison Hero Figure (4 panels, REAL metrics only!)
    metrics_json = metrics_dir / "model_metrics.json"
    if metrics_json.exists():
        manifest = json.loads(metrics_json.read_text(encoding="utf-8"))
        mdf = pd.DataFrame(manifest["movielens_models"])
        short_names = [
            n.replace("Catalog Baseline (Recency+Genre)", "Catalog\nBaseline")
             .replace("BoW + Cosine (Genres Only)", "BoW\n(Genres)")
             .replace("TF-IDF + Cosine (Genres Only)", "TF-IDF\n(Genres)")
             .replace("BoW + Cosine (Weighted Content)", "BoW\n(Weighted)")
             .replace("TF-IDF + Cosine (Weighted Content)", "TF-IDF ★\n(Weighted)")
             .replace("Sparse Cosine KNN (Weighted Content)", "Cosine KNN\n(Weighted)")
             .replace("TF-IDF + LSA/SVD (Dense Semantic)", "TF-IDF+LSA\n(Dense)")
            for n in mdf["model_name"]
        ]
        bar_cols = [PALETTE["gold"] if "SELECTED" in s else PALETTE["navy"] for s in mdf["status"]]

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
        x = np.arange(len(mdf))

        # Panel 1: Franchise Proxy Ranking
        w = 0.36
        axes[0, 0].bar(x - w / 2, mdf["mrr@10"], w, label="MRR@10 (proxy)", color=PALETTE["navy"])
        axes[0, 0].bar(x + w / 2, mdf["ndcg@10"], w, label="NDCG@10 (proxy)", color=PALETTE["gold"])
        axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(short_names, fontsize=7.6)
        axes[0, 0].set_ylim(0, 1.05); axes[0, 0].legend(fontsize=8)
        axes[0, 0].set_title("A. Franchise-Series Proxy Ranking (Title-Aware Advantage Disclosed)")
        axes[0, 0].grid(axis="y", alpha=0.6); axes[0, 0].spines[["top", "right"]].set_visible(False)

        # Panel 2: Genre Alignment & ILD Diversity
        axes[0, 1].bar(x - w / 2, mdf["genre_jaccard_align@10"], w, label="Genre Jaccard Align@10", color=PALETTE["teal"])
        axes[0, 1].bar(x + w / 2, mdf["intra_list_diversity@10"], w, label="Intra-List Diversity@10", color=PALETTE["purple"])
        axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(short_names, fontsize=7.6)
        axes[0, 1].set_ylim(0, 1.05); axes[0, 1].legend(fontsize=8)
        axes[0, 1].set_title("B. Genre Consistency vs. Intra-List Diversity")
        axes[0, 1].grid(axis="y", alpha=0.6); axes[0, 1].spines[["top", "right"]].set_visible(False)

        # Panel 3: Catalog Coverage
        bars3 = axes[1, 0].bar(x, mdf["catalog_coverage@10"], color=bar_cols, width=0.55)
        for b in bars3:
            axes[1, 0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.2f}", ha="center", fontsize=8)
        axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(short_names, fontsize=7.6)
        axes[1, 0].set_ylim(0, max(mdf["catalog_coverage@10"].max() * 1.25, 0.5))
        axes[1, 0].set_title("C. Catalog Coverage@10 (500 Random Queries)")
        axes[1, 0].grid(axis="y", alpha=0.6); axes[1, 0].spines[["top", "right"]].set_visible(False)

        # Panel 4: Latency (ms)
        bars4 = axes[1, 1].bar(x, mdf["latency_mean_ms"], color=bar_cols, width=0.55)
        for b in bars4:
            axes[1, 1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.2f}ms", ha="center", fontsize=7.8)
        axes[1, 1].set_xticks(x); axes[1, 1].set_xticklabels(short_names, fontsize=7.6)
        axes[1, 1].set_ylabel("Mean Query Latency (ms)")
        axes[1, 1].set_title("D. Top-10 Retrieval Latency (CPU, Lower Is Better)")
        axes[1, 1].grid(axis="y", alpha=0.6); axes[1, 1].spines[["top", "right"]].set_visible(False)

        fig.suptitle("CineMatch v2 — Real Model Comparison (MovieLens movies.csv, Held-out series, 9,742 movies)",
                     fontsize=13.5, fontweight="bold", y=1.01)
        p_main = fig_dir / "model_comparison.png"
        fig.savefig(p_main); plt.close(fig)
        _copy_to_pres(p_main, pres_dir)
        _copy_to_pres(p_main, pres_dir / "13_model_comparison")
        _copy_to_pres(p_main, pres_dir / "12_model_evaluation")

        # Quality vs Speed Scatter
        fig, ax = plt.subplots(figsize=(8.8, 5.2))
        q_score = 0.55 * mdf["ndcg@10"] + 0.30 * mdf["genre_jaccard_align@10"] + 0.15 * mdf["decade_align@10"]
        sizes = np.maximum(mdf["matrix_memory_mb"] * 90 + 120, 120)
        for i, row in mdf.iterrows():
            c = PALETTE["gold"] if "SELECTED" in row["status"] else PALETTE["navy"]
            ax.scatter(row["latency_mean_ms"], q_score.iloc[i], s=sizes.iloc[i], color=c, alpha=0.85, edgecolors="black", linewidths=0.8)
            ax.annotate(short_names[i].replace("\n", " "), (row["latency_mean_ms"], q_score.iloc[i]),
                        xytext=(7, 5), textcoords="offset points", fontsize=8)
        ax.set_xlabel("Mean Top-10 Retrieval Latency (ms) — Lower Is Faster")
        ax.set_ylabel("Composite Proxy Score (0.55 NDCG + 0.30 Genre + 0.15 Decade)")
        ax.set_title("Quality vs. Retrieval Speed Trade-off (Bubble Size ∝ Index Memory)")
        ax.grid(True, alpha=0.6); ax.spines[["top", "right"]].set_visible(False)
        p = fig_dir / "quality_vs_speed_tradeoff.png"
        fig.savefig(p); plt.close(fig); _copy_to_pres(p, pres_dir / "13_model_comparison")

        # Credits.csv comparison chart
        if manifest.get("credits_models"):
            cdf = pd.DataFrame(manifest["credits_models"])
            fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
            xc = np.arange(len(cdf))
            clabels = [n.replace(" (", "\n(") for n in cdf["model_name"]]
            axes[0].bar(xc - 0.18, cdf["dir_hit_rate@10"], 0.34, label="Director Hit Rate@10", color=PALETTE["teal"])
            axes[0].bar(xc + 0.18, cdf["dir_mrr@10"], 0.34, label="Director MRR@10", color=PALETTE["gold"])
            axes[0].set_xticks(xc); axes[0].set_xticklabels(clabels, fontsize=8)
            axes[0].set_ylim(0, 1.1); axes[0].legend(fontsize=8)
            axes[0].set_title("Same director · 300 queries, 45,432 movies")
            axes[0].grid(axis="y", alpha=0.6); axes[0].spines[["top", "right"]].set_visible(False)

            axes[1].bar(xc, cdf["latency_mean_ms"], color=[PALETTE["navy"], PALETTE["slate"], PALETTE["gold"]], width=0.5)
            for i, v in enumerate(cdf["latency_mean_ms"]):
                axes[1].text(i, v + 0.2, f"{v:.2f}ms", ha="center", fontsize=8.5)
            axes[1].set_xticks(xc); axes[1].set_xticklabels(clabels, fontsize=8)
            axes[1].set_ylabel("Mean Latency (ms)")
            axes[1].set_title("Top-10 Sparse Retrieval Latency Across 45,432 Movies")
            axes[1].grid(axis="y", alpha=0.6); axes[1].spines[["top", "right"]].set_visible(False)
            fig.suptitle("TMDB credits.csv Track — Cross-Field (Cast Only) vs. Director Included", fontsize=13, fontweight="bold")
            p = fig_dir / "credits_model_comparison.png"
            fig.savefig(p); plt.close(fig); _copy_to_pres(p, pres_dir / "13_model_comparison")


def generate_architecture_diagrams(fig_dir: Path, pres_dir: Path) -> None:
    # 1. System Architecture
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")
    _draw_box(ax, 0.3, 3.0, 2.1, 1.4, "Raw Datasets", "movies.csv (9,742 ML)\ncredits.csv (45,476 rows)\nlinks, metadata, ratings", facecolor="#334155")
    _draw_box(ax, 3.0, 3.0, 2.2, 1.4, "src/data/ Pipeline", "Validate · ID-Check\nSafe ast.literal_eval\nParquet Output", facecolor="#1E3A5F")
    _draw_box(ax, 5.8, 3.0, 2.2, 1.4, "ML & Evaluation", "BoW · TF-IDF · KNN · LSA\nCF, SVD & hybrid\nMetrics & Tracking", facecolor="#1F7A8C")
    _draw_box(ax, 8.6, 3.0, 2.9, 1.4, "artifacts/ Store", "Joblib Models\nTF-IDF Vectorizer\nProduction Manifest", facecolor="#B45309")

    _draw_box(ax, 2.2, 0.7, 3.4, 1.35, "RecommendationService", "src/recommendation/service.py\nLoads saved artifacts once\nSearch · Explain · Cold-Start", facecolor="#1E3A5F")
    _draw_box(ax, 6.4, 1.35, 2.5, 0.9, "FastAPI Backend", "app/backend/main.py\nREST + Pydantic + OpenAPI", facecolor="#2E7D32")
    _draw_box(ax, 6.4, 0.25, 2.5, 0.9, "Streamlit UI (v2)", "app/frontend/ (7 pages)\nCineMatch Dark Theme", facecolor="#991B1B")
    _draw_box(ax, 9.5, 0.7, 2.0, 1.35, "User / Instructor", "Interactive Demo\nPerformance Dashboard\nLive API Docs", facecolor="#4C1D95")

    _draw_arrow(ax, 2.4, 3.7, 3.0, 3.7)
    _draw_arrow(ax, 5.2, 3.7, 5.8, 3.7)
    _draw_arrow(ax, 8.0, 3.7, 8.6, 3.7)
    _draw_arrow(ax, 10.05, 3.0, 4.0, 2.08)
    _draw_arrow(ax, 5.6, 1.55, 6.4, 1.8)
    _draw_arrow(ax, 5.6, 1.15, 6.4, 0.7)
    _draw_arrow(ax, 8.9, 1.8, 9.5, 1.55)
    _draw_arrow(ax, 8.9, 0.7, 9.5, 1.1)
    ax.set_title("CineMatch v2 — End-to-End System Architecture", fontsize=14, fontweight="bold", pad=12)
    p = fig_dir / "arch_system_architecture.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, pres_dir / "15_application_architecture")

    # 2. Data Preprocessing Pipeline
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 3.2); ax.axis("off")
    steps = [
        (0.2, "1. Discover &\nFingerprint", "Check data/raw/\n& SHA-256 hash"),
        (2.55, "2. Validate &\nID-Check", "Schema checks\nFlag ML vs TMDB\nID mismatch"),
        (4.9, "3. Clean &\nDeduplicate", "Drop dup IDs\nFlag dup titles\nHandle no-genre"),
        (7.25, "4. Safe Parse\n& Extract", "ast.literal_eval\nRegex year parse\nCast & Director"),
        (9.6, "5. Export &\nAudit Log", "Parquet files\ncleaning_summary.csv\nValidation JSON"),
    ]
    colors = ["#334155", "#C82829", "#1E3A5F", "#1F7A8C", "#2E7D32"]
    for i, ((sx, t, s), c) in enumerate(zip(steps, colors)):
        _draw_box(ax, sx, 0.85, 2.05, 1.5, t, s, facecolor=c)
        if i < len(steps) - 1:
            _draw_arrow(ax, sx + 2.05, 1.6, steps[i + 1][0], 1.6)
    ax.set_title("Data Cleaning & Preprocessing Pipeline (Safe parsing and explicit ID mapping)", fontsize=13, fontweight="bold")
    p = fig_dir / "arch_data_pipeline.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, pres_dir / "07_preprocessing_summary")

    # 3. ML Pipeline & Content-Based Workflow
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 3.2); ax.axis("off")
    ml_steps = [
        (0.2, "Feature Soup", "Prefixed tokens:\ngenre_*, decade_*\ncast_*, dir_*"),
        (2.6, "Vectorization", "BoW / TF-IDF\nSparse L2-norm\n(No dense N×N!)"),
        (5.0, "Retrieval", "linear_kernel\nSparse Cosine KNN\nLSA/SVD Dense"),
        (7.4, "Filter & Rank", "Exclude query ID\nOptional genre/\ndecade mask"),
        (9.8, "Explainable\nTop-N", "Shared terms,\ngenres, era,\nsimilarity score"),
    ]
    colors_ml = ["#1E3A5F", "#1F7A8C", "#5E35B1", "#B45309", "#2E7D32"]
    for i, ((sx, t, s), c) in enumerate(zip(ml_steps, colors_ml)):
        _draw_box(ax, sx, 0.85, 2.0, 1.5, t, s, facecolor=c)
        if i < len(ml_steps) - 1:
            _draw_arrow(ax, sx + 2.0, 1.6, ml_steps[i + 1][0], 1.6)
    ax.set_title("Content-Based Recommendation Workflow (Sparse Top-K Retrieval)", fontsize=13, fontweight="bold")
    p = fig_dir / "arch_content_based_workflow.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, pres_dir / "09_model_architectures")

    # 4. Collaborative & Hybrid Ready Architecture
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.0); ax.axis("off")
    _draw_box(ax, 0.3, 2.35, 2.4, 1.1, "User ratings", "ratings_small.csv\nChronological 70/15/15", facecolor="#64748B")
    _draw_box(ax, 3.2, 2.35, 2.6, 1.1, "Collaborative Filtering", "Item cosine · User KNN\nMean-Centered SVD CF", facecolor="#1E3A5F")
    _draw_box(ax, 0.3, 0.55, 2.4, 1.1, "Movie Content", "Title · Genres · Decade\nCast · Director · Overview", facecolor="#1F7A8C")
    _draw_box(ax, 3.2, 0.55, 2.6, 1.1, "Content-Based Model", "TF-IDF Cosine Profile\nPlot and credits", facecolor="#2E7D32")
    _draw_box(ax, 6.5, 1.4, 2.5, 1.2, "Hybrid Fusion", "Min-max scaling\nalpha * CF + (1-a) * CB", facecolor="#B45309")
    _draw_box(ax, 9.6, 1.4, 2.1, 1.2, "Top-N + Fallback", "New item → Content\nNew user → Baseline", facecolor="#4C1D95")
    _draw_arrow(ax, 2.7, 2.9, 3.2, 2.9)
    _draw_arrow(ax, 2.7, 1.1, 3.2, 1.1)
    _draw_arrow(ax, 5.8, 2.9, 6.5, 2.2)
    _draw_arrow(ax, 5.8, 1.1, 6.5, 1.8)
    _draw_arrow(ax, 9.0, 2.0, 9.6, 2.0)
    ax.text(6.0, 0.15, "Select on validation NDCG@10. Refit on train + validation. Exclude seen titles.",
            ha="center", fontsize=8.5, style="italic", color="#475569")
    ax.set_title("Personalized ranking from past interactions", fontsize=13, fontweight="bold")
    p = fig_dir / "arch_collaborative_hybrid_workflow.png"
    fig.savefig(p); plt.close(fig); _copy_to_pres(p, pres_dir / "09_model_architectures")


def generate_ratings_charts(processed, figures, pres, comp):
    """All plots and presentation tables come from saved data or the measured grid."""
    def save(fig, name, folder):
        target = figures / (name + ".png")
        fig.tight_layout()
        fig.savefig(target)
        plt.close(fig)
        _copy_to_pres(target, pres / folder)

    r = pd.read_parquet(processed / "ratings.parquet")
    users = r.groupby("userId").size()
    counts = r.groupby("movieId").size()
    empty = 1 - len(r) / (len(users) * len(counts))
    eda = "06_eda_visualizations"
    summary = pres / "05_data_understanding"
    summary.mkdir(exist_ok=True)
    pd.DataFrame({"rating": r.rating.describe(), "ratings_per_user": users.describe(),
                  "ratings_per_movie": counts.describe()}).to_csv(summary / "ratings_statistics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    values = r.rating.value_counts().sort_index()
    axes[0].bar(values.index, values, width=.38, color=PALETTE["teal"])
    axes[0].set(xticks=values.index, xlabel="Stars", ylabel="Events", title="Observed ratings")
    axes[1].plot(range(1, len(counts)+1), counts.sort_values(ascending=False), color=PALETTE["navy"], lw=2.4)
    axes[1].set(yscale="log", xlabel="Film rank by frequency", ylabel="Ratings per film (log)",
                title=f"{len(users):,} users × {len(counts):,} rated films · {empty:.2%} empty")
    save(fig, "eda_ratings", eda)

    if (processed / "tmdb_metadata_processed.parquet").is_file():
        meta = pd.read_parquet(processed / "tmdb_metadata_processed.parquet")
        numeric = meta[["vote_count", "popularity", "vote_average", "runtime", "budget", "revenue"]].copy()
        numeric.loc[meta.vote_count == 0, "vote_average"] = np.nan
        numeric.loc[meta.runtime <= 0, "runtime"] = np.nan
        numeric.describe().to_csv(summary / "metadata_statistics.csv")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(numeric.corr(method="spearman"), center=0, cmap="RdBu_r", vmin=-1, vmax=1,
                    annot=True, fmt=".2f", ax=ax)
        ax.set_title("TMDB metadata · Spearman correlation on available pairs")
        save(fig, "eda_metadata_correlation", eda)

    tested = pd.read_csv(comp / "ratings_comparison.csv").sort_values("validation_ndcg")
    tuned = pd.read_csv(comp / "ratings_tuning.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
    y = np.arange(len(tested))
    for offset, field, label, color in [(-.19, "validation_ndcg", "Validation", "slate"), (.19, "ndcg@10", "Test", "teal")]:
        bars = axes[0].barh(y+offset, tested[field], height=.36, label=label, color=PALETTE[color])
        axes[0].bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    axes[0].set(yticks=y, yticklabels=tested.model_name, title="Ranking quality · NDCG@10",
                xlim=(0, tested.validation_ndcg.max()*1.25))
    axes[0].legend(loc="lower right")
    bars = axes[1].barh(tested.model_name, tested["catalog_coverage@10"],
                        color=[PALETTE["gold" if picked else "navy"] for picked in tested.selected])
    axes[1].bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    axes[1].set(title="Test catalog coverage@10", xlim=(0, tested["catalog_coverage@10"].max()*1.24))
    fig.suptitle("Personalized ranking  /  Finalists ordered by validation score", fontweight="bold")
    save(fig, "ratings_comparison", "13_model_comparison")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, name, param in zip(axes, ("user_cf", "svd", "hybrid"), ("neighbors", "factors", "alpha")):
        subset = tuned[tuned.model_name == name]
        grid = [json.loads(v)[param] for v in subset.parameters]
        vals = subset["ndcg@10"].to_numpy()
        i = vals.argmax()
        ax.plot(grid, vals, "o-", color=PALETTE["teal"])
        ax.scatter(grid[i], vals[i], color=PALETTE["gold"], s=90, zorder=3)
        ax.set(title=name, xlabel=param, xticks=grid)
        ax.grid(axis="y", alpha=.55)
    axes[0].set_ylabel("Validation NDCG@10")
    fig.suptitle("Tuning on earlier interactions  /  Gold marks the validation choice", fontweight="bold")
    save(fig, "ratings_tuning", "11_hyperparameter_tuning")

    features = tuned[tuned.model_name == "tfidf"].copy()
    features = pd.concat([features.reset_index(drop=True), pd.json_normalize(features.parameters.map(json.loads).tolist())], axis=1)
    features.drop(columns=["parameters"]).to_csv(pres / "08_feature_selection/ratings_features.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [f"{v.features}  /  g{v.genre_weight} · {v.vocab//1000}k · 1–{v.ngram}" for v in features.itertuples()]
    bars = ax.barh(labels, features["ndcg@10"], color=PALETTE["teal"])
    ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.set(xlim=(0, features["ndcg@10"].max()*1.2), xlabel="Validation NDCG@10",
           title="TF-IDF profiles  /  feature set, genre repeats, vocabulary cap and n-grams")
    save(fig, "ratings_features", "08_feature_selection")


def main() -> None:
    cfg = load_config()
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    pres_dir = resolve_path(cfg["paths"]["presentation_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    comp_dir = resolve_path(cfg["paths"]["model_comparison_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    movies_df = pd.read_parquet(processed_dir / "movies_processed.parquet")
    credits_df = pd.read_parquet(processed_dir / "credits_processed.parquet")

    generate_eda_charts(movies_df, credits_df, fig_dir, pres_dir)
    generate_preprocessing_and_experiment_charts(fig_dir, pres_dir, metrics_dir, comp_dir)
    generate_architecture_diagrams(fig_dir, pres_dir)
    manifest = json.loads((metrics_dir / "model_metrics.json").read_text())
    history = resolve_path(cfg["paths"]["experiments_dir"]) / "experiments_summary.csv"
    if history.exists() and manifest.get("run_batch"):
        runs = pd.read_csv(history, dtype=str, keep_default_na=False)
        batch = runs.loc[runs["batch_id"] == manifest["run_batch"]]
        if not batch.empty:
            destination = pres_dir / "10_training_experiments"
            destination.mkdir(parents=True, exist_ok=True)
            batch.to_csv(destination / "experiment_runs.csv", index=False)
    if manifest.get("ratings"):
        generate_ratings_charts(processed_dir, fig_dir, pres_dir, comp_dir)
    logger.info("Generated all presentation-ready visualizations in %s", fig_dir)


if __name__ == "__main__":
    main()
