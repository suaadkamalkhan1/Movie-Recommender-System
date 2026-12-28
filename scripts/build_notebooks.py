"""Build and execute all 10 academic Jupyter notebooks from real modules & data.

Every notebook begins with clear objectives and beginner-friendly explanations,
executes real code reusing ``src/``, displays concise tables/charts, and concludes
with verified key findings. All notebooks are executed with nbclient so outputs
are saved and reproducible from a fresh kernel.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def _setup_cell() -> str:
    return (
        "import sys, json\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
        "if str(ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(ROOT))\n"
        "pd.set_option('display.max_columns', 20)\n"
        "pd.set_option('display.width', 120)\n"
        "DATA = ROOT / 'data/processed'\n"
        "COMP = ROOT / 'reports/model_comparison'\n"
        "FIG = ROOT / 'reports/figures'\n"
        "MODELS = ROOT / 'artifacts/models'\n"
        "print('Project:', ROOT.name)"

    )


def _build_notebooks() -> dict[str, list]:
    return {
        "01_data_understanding.ipynb": [
            new_markdown_cell(r"""# 01 · Data understanding

Identify every input and separate film identifiers from user interactions. Confirm the actual release dates in this historical snapshot."""),
            new_code_cell(_setup_cell()),
            new_code_cell(r"""from src.data.loader import discover_datasets, load_movielens_movies, load_tmdb_credits
from src.data.validation import validate_movielens_movies, validate_tmdb_credits, check_id_space_compatibility

discovery = discover_datasets()
print('Detected mode:', discovery['mode'])
print('Missing Kaggle files:', discovery['missing_kaggle_files'])
pd.DataFrame(discovery['files']).T[['filename', 'exists', 'size_mb', 'fingerprint']]"""),
            new_markdown_cell(r"""## 1. MovieLens `movies.csv` Inspection"""),
            new_code_cell(r"""movies_raw = load_movielens_movies()
print('Shape:', movies_raw.shape)
print('Dtypes:\n', movies_raw.dtypes)
print('\nMemory (MB):', round(movies_raw.memory_usage(deep=True).sum() / (1024**2), 3))
print('\nNull counts:\n', movies_raw.isnull().sum())
display(movies_raw.head(5))
display(movies_raw.tail(5))"""),
            new_code_cell(r"""ml_val = validate_movielens_movies(movies_raw)
print(json.dumps(ml_val, indent=2))
dups = movies_raw[movies_raw['title'].duplicated(keep=False)].sort_values('title')
print('\nDuplicate title rows in movies.csv:')
display(dups)"""),
            new_markdown_cell(r"""## 2. TMDB `credits.csv` Inspection & Critical ID-Space Verification"""),
            new_code_cell(r"""credits_raw = load_tmdb_credits()
print('Shape:', credits_raw.shape)
print('Memory (MB):', round(credits_raw.memory_usage(deep=True).sum() / (1024**2), 2))
cr_val = validate_tmdb_credits(credits_raw)
print(json.dumps(cr_val, indent=2))
display(credits_raw.head(3).assign(cast=credits_raw['cast'].str[:120], crew=credits_raw['crew'].str[:120]))"""),
            new_code_cell(r"""compat = check_id_space_compatibility(movies_raw, credits_raw)
print(json.dumps(compat, indent=2))"""),
            new_code_cell(r"""report = json.loads((ROOT/'data/interim/dataset_validation_report.json').read_text())
display(pd.DataFrame({k: dict(rows=v['rows'], columns=v['cols'], missing=sum(v['null_counts'].values()))
                      for k,v in report['validations'].items()}).T)
meta = pd.read_parquet(DATA/'tmdb_metadata_processed.parquet')
dates = meta.release_date_parsed
print(dates.min(), dates.max(), 'after July 2017:', (dates > '2017-07-31').sum())
display(pd.DataFrame(report['validations']['tmdb_metadata']['null_counts'].items(), columns=['field','missing']))"""),
            new_markdown_cell(r"""## 3. Data Dictionary Preview"""),
            new_code_cell(r"""dd = pd.read_csv(ROOT / 'reports/presentation_assets/04_data_dictionary.csv')
display(dd)"""),
            new_markdown_cell(r"""## Observations and conclusion

MovieLens has 9,742 rows. Credits and metadata have different raw row counts and use TMDB IDs. The 2,796 shared integer values cannot serve as a bridge. The release dates include 40 later than July 2017, so the snapshot description is approximate."""),
        ],
        "02_exploratory_data_analysis.ipynb": [
            new_markdown_cell(r"""# 02 · Exploratory data analysis

Measure genre skew, release patterns, collaborations, missingness and sparse feedback. Interpret counts as observations about this sample."""),
            new_code_cell(_setup_cell()),
            new_code_cell(r"""from collections import Counter
from IPython.display import Image, display
movies_df = pd.read_parquet(ROOT / 'data/processed/movies_processed.parquet')
credits_df = pd.read_parquet(ROOT / 'data/processed/credits_processed.parquet')
print('Movies shape:', movies_df.shape, '| Credits shape:', credits_df.shape)
display(movies_df['release_year'].describe())
display(credits_df[['cast_count', 'crew_count']].describe())"""),
            new_markdown_cell(r"""## Genre & Release-Year Distributions"""),
            new_code_cell(r"""g_counts = Counter(g for gs in movies_df['genres_list'] for g in gs)
print('Top 10 genres:', g_counts.most_common(10))
display(Image(filename=str(ROOT / 'reports/figures/eda_genre_distribution.png')))
display(Image(filename=str(ROOT / 'reports/figures/eda_movies_per_year.png')))"""),
            new_markdown_cell(r"""## Actors, Directors & Long-Tail Distributions (`credits.csv`)"""),
            new_code_cell(r"""display(Image(filename=str(ROOT / 'reports/figures/eda_top_actors.png')))
display(Image(filename=str(ROOT / 'reports/figures/eda_top_directors.png')))
display(Image(filename=str(ROOT / 'reports/figures/eda_credits_cast_crew_dist.png')))"""),
            new_markdown_cell(r"""## Correlations & Data Quality"""),
            new_code_cell(r"""display(Image(filename=str(ROOT / 'reports/figures/eda_genre_cooccurrence.png')))
display(Image(filename=str(ROOT / 'reports/figures/eda_decade_genre_heatmap.png')))
display(Image(filename=str(ROOT / 'reports/figures/eda_missing_and_quality.png')))"""),
            new_code_cell(r"""r = pd.read_parquet(DATA/'ratings.parquet')
print('Sparsity:', 1-len(r)/(r.userId.nunique()*r.movieId.nunique()))
display(r.rating.describe(), r.groupby('userId').size().describe())
display(Image(filename=str(FIG/'eda_ratings.png'), width=900))
display(Image(filename=str(FIG/'eda_metadata_correlation.png'), width=800))"""),
            new_markdown_cell(r"""## Observations and conclusion

Drama appears 4,361 times. Recent decades have more catalog entries, which can reflect collection bias. John Wayne leads the top-five cast counts and John Ford the director counts. The median user has 70 ratings and the median rated film has four. Sparse feedback favors CSR storage. Popularity tracks vote volume closely (Spearman about 0.89), so adding both can reinforce exposure bias."""),
        ],
        "03_data_preprocessing.ipynb": [
            new_markdown_cell(r"""# 03 · Data preprocessing

Reproduce cleaning on raw records, inspect the full pipeline log and validate exported identities."""),
            new_code_cell(_setup_cell()),
            new_code_cell(r"""from src.data.loader import load_movielens_movies, load_tmdb_credits
from src.data.preprocessing import preprocess_movielens_movies, preprocess_tmdb_credits
from src.data.integration import clean_ratings
movies, _ = preprocess_movielens_movies(load_movielens_movies())
sample, _ = preprocess_tmdb_credits(load_tmdb_credits(nrows=6))
display(sample[['tmdb_id','top_cast','directors']])
print('Empty genres after cleaning:', (~movies.has_genres).sum())"""),
            new_code_cell(r"""summary_df = pd.read_csv(ROOT / 'data/processed/cleaning_summary.csv')
display(summary_df)"""),
            new_code_cell(r"""movies_proc = pd.read_parquet(ROOT / 'data/processed/movies_processed.parquet')
credits_proc = pd.read_parquet(ROOT / 'data/processed/credits_processed.parquet')
print('Processed movies_processed.parquet:', movies_proc.shape)
print('Processed credits_processed.parquet:', credits_proc.shape)
display(movies_proc[['movieId', 'title_raw', 'display_title', 'release_year', 'decade', 'genres_clean', 'has_duplicate_title']].head(6))
display(credits_proc[['tmdb_id', 'top_cast_str', 'director_str', 'cast_count', 'crew_count']].head(5))"""),
            new_code_cell(r"""from IPython.display import Image, display
display(Image(filename=str(ROOT / 'reports/figures/preprocessing_before_after.png')))"""),
            new_code_cell(r"""from src.data.loader import load_optional_csv
joined = pd.read_parquet(DATA/'catalog.parquet')
clean = clean_ratings(load_optional_csv('ratings_small'), movies.movieId)
assert joined.movieId.is_unique and len(joined) == len(movies)
assert not clean.duplicated(['userId','movieId']).any()
assert joined.loc[joined.movieId.eq(1),'tmdb_id'].item() == 862
print('Enriched movies:', joined.tmdb_id.count(), 'Ratings:', len(clean))
display(joined[['movieId','tmdb_id','display_title','directors']].head())"""),
            new_markdown_cell(r"""## Observations and conclusion

The pipeline removes 44 extra credits records while retaining distinct movies with duplicate titles. It preserves 217 catalog titles without verified enrichment. The ratings sample loses 2,761 events outside the catalog. A repeated user–movie pair would keep the earliest valid observation."""),
        ],
        "04_feature_engineering.ipynb": [
            new_markdown_cell(r"""# 04 · Feature engineering and selection

Inspect weighted tokens and compare feature sets. Series matching and user preference answer different questions."""),
            new_code_cell(_setup_cell()),
            new_code_cell(r"""from src.features.engineering import build_movie_feature_corpus, build_credits_feature_corpus
movies_df = pd.read_parquet(ROOT / 'data/processed/movies_processed.parquet')
credits_df = pd.read_parquet(ROOT / 'data/processed/credits_processed.parquet')
sample_docs = build_movie_feature_corpus(movies_df.head(3), mode='weighted_title_genres_decade')
for title, doc in zip(movies_df['display_title'].head(3), sample_docs):
    print(f'{title:35s} -> {doc}')
print('\nCredits sample (TMDB 862 Toy Story):')
ts_row = credits_df[credits_df['tmdb_id'] == 862]
print(build_credits_feature_corpus(ts_row, mode='weighted_cast_director_crew')[0])"""),
            new_code_cell(r"""feat_df = pd.read_csv(ROOT / 'reports/presentation_assets/feature_selection_comparison.csv')
display(feat_df[['feature_set', 'vocab_size', 'franchise_mrr@10', 'franchise_ndcg@10', 'genre_jaccard_align@10', 'decade_align@10', 'catalog_coverage@10', 'intra_list_diversity@10', 'observation']])"""),
            new_code_cell(r"""from IPython.display import Image, display
display(Image(filename=str(ROOT / 'reports/figures/feature_selection_comparison.png')))"""),
            new_code_cell(r"""from src.features.engineering import build_profile_corpus
c = pd.read_parquet(DATA/'catalog.parquet')
print(build_profile_corpus(c.head(1), 'rich')[0])
features = pd.read_csv(ROOT/'reports/presentation_assets/08_feature_selection/ratings_features.csv')
display(features[['features','genre_weight','ngram','vocab','ndcg@10']])
display(Image(filename=str(FIG/'ratings_features.png'), width=840))"""),
            new_markdown_cell(r"""## Observations and conclusion

Title alone excels at the title-derived validation task but has weak genre alignment. In user profiles the best tested TF-IDF uses rich bigrams, narrowly ahead of basic unigrams. Adding language to rich unigrams reduced validation NDCG. IDs, financial outcomes and snapshot votes stay out of the text."""),
        ],
        "05_baseline_models.ipynb": [
            new_markdown_cell(r"""# 05 · Baselines

Contrast recency-based discovery with popularity from past interactions. Compare against the same eligible users as all personalized rankers."""),
            new_code_cell(_setup_cell()),
            new_code_cell(r"""import joblib
movies_df = pd.read_parquet(ROOT / 'data/processed/movies_processed.parquet')
base = joblib.load(ROOT / 'artifacts/models/catalog_baseline.joblib')
print('Effective baseline mode:', base.effective_mode)
top10 = base.recommend_top(top_n=10)
id_map = movies_df.set_index('movieId')
display(pd.DataFrame([{'movieId': m, 'title': id_map.loc[m, 'display_title'], 'genres': id_map.loc[m, 'genres_clean'], 'baseline_score': round(s, 4)} for m, s in top10]))"""),
            new_code_cell(r"""from src.evaluation.splits import chronological_rating_split
r = pd.read_parquet(DATA / 'ratings.parquet')
train, val, test = chronological_rating_split(r)
print('Train, validation, test:', len(train), len(val), len(test))
for before, after in [(train, val), (val, test)]:
    latest = before.groupby('userId').timestamp.max()
    earliest = after.groupby('userId').timestamp.min()
    assert (latest.loc[earliest.index] < earliest).all()"""),
            new_code_cell(r"""from src.models.profile import ProfileRanker
from src.evaluation.ratings import ranking_cases, evaluate_ranker
catalog = pd.read_parquet(DATA/'catalog.parquet')
model = ProfileRanker('popularity').fit(train, catalog)
cases = ranking_cases(train, val, 4)
genres = {m:set(g) for m,g in zip(catalog.movieId,catalog.genres_list)}
display(evaluate_ranker(model, cases, genres, val))
display(pd.read_csv(COMP/'ratings_comparison.csv').query("model_name == 'popularity'"))"""),
            new_markdown_cell(r"""## Observations and conclusion

Counting how many people rated a film is simple and competitive with several content profiles. It repeats many of the same films, covering only about 1.7% of fitted items on test. Recency works without ratings and is evaluated separately."""),
        ],
        "06_content_based_models.ipynb": [
            new_markdown_cell(r"""# 06 · Content-based models

Run sparse and low-rank retrieval, inspect shared terms and distinguish KNN retrieval from a new feature representation."""),
            new_code_cell(_setup_cell()),
            new_code_cell(r"""import joblib
from src.models.content_tfidf import TFIDFRecommender
from src.features.engineering import build_movie_feature_corpus
movies = pd.read_parquet(DATA/'movies_processed.parquet')
docs = build_movie_feature_corpus(movies)
model = TFIDFRecommender(max_features=5000, ngram_range=(1,1)).fit(movies.movieId.tolist(), docs)
print('Sparse shape, nonzeros:', model.matrix.shape, model.matrix.nnz)
for key in ('bow_weighted','tfidf_weighted','tfidf_knn_weighted','tfidf_lsa_weighted'):
    index = joblib.load(MODELS / (key+'.joblib'))
    print(key, index.recommend_similar(1, 3))
print(model.get_shared_terms(model.id_to_idx[1],model.id_to_idx[3114]))"""),
            new_code_cell(r"""with (ROOT / 'reports/model_comparison/case_studies.json').open() as fh:
    cs = json.load(fh)
for item in cs[:5]:
    print(f"\n=== {item['query_title']} {item['query_genres']} ===")
    for r in item['tfidf_weighted_top5']:
        print(f"  - {r['display_title']:42s} sim={r['cosine_similarity']:.4f} | shared={r['shared_terms']}")"""),
            new_code_cell(r"""metrics = json.loads((ROOT / 'reports/metrics/model_metrics.json').read_text())
print('Empirical TF-IDF vs Sparse Cosine KNN top-10 set overlap:', metrics['selected_production_model']['tfidf_knn_top10_overlap'])
display(pd.DataFrame(metrics['credits_models']))"""),
            new_markdown_cell(r"""## Observations and conclusion

KNN and direct cosine on the same normalized documents share 92.5% of their top-ten items on average. Ties can change membership. LSA represents co-occurrence in latent dimensions. The cast-only retrieval experiment hides the director, while the collaboration indexes explicitly include directors."""),
        ],
        "07_collaborative_filtering.ipynb": [
            new_markdown_cell(r"""# 07 · Collaborative filtering

Fit sparse item cosine, user neighbors and centered SVD using the real history. Separate explicit rating error from top-ten ranking."""),
            new_code_cell(_setup_cell()),
            new_code_cell(r"""from src.evaluation.splits import chronological_rating_split
r = pd.read_parquet(DATA / 'ratings.parquet')
train, val, test = chronological_rating_split(r)
print('Train, validation, test:', len(train), len(val), len(test))
for before, after in [(train, val), (val, test)]:
    latest = before.groupby('userId').timestamp.max()
    earliest = after.groupby('userId').timestamp.min()
    assert (latest.loc[earliest.index] < earliest).all()"""),
            new_code_cell(r"""from src.models.profile import ProfileRanker
from src.evaluation.ratings import ranking_cases
from src.evaluation.metrics import rmse, mae
catalog = pd.read_parquet(DATA/'catalog.parquet')
uid, history, targets = ranking_cases(train, val, 4)[0]
for name, params in [('item_cf',{}),('user_cf',{'neighbors':30}),('svd',{'factors':32})]:
    model = ProfileRanker(name, **params).fit(train, catalog)
    recs = model.recommend(history, top_n=5, user_id=uid)
    assert not set(history).intersection(dict(recs))
    print(name, model.index.user_item.shape, recs)
pred = [model.index.predict_rating(row.userId, row.movieId) for row in val.itertuples()]
print('Validation rating errors:', rmse(val.rating, pred), mae(val.rating, pred))"""),
            new_code_cell(r"""table = pd.read_csv(COMP/'ratings_tuning.csv')
display(table[table.model_name.isin(['item_cf','user_cf','svd'])][['model_name','parameters','ndcg@10','rmse','mae']])"""),
            new_markdown_cell(r"""## Observations and conclusion

Item cosine narrowly leads user CF on validation. The best user neighborhood has 30 neighbors. Of 12, 32 and 64 factors, 32 gave the best ranking score. SVD predicts stars, while the neighbor models here produce ranking scores only."""),
        ],
        "08_hybrid_recommendation.ipynb": [
            new_markdown_cell(r"""# 08 · Hybrid recommendation

Combine normalized collaborative and text scores over a shared candidate list. Inspect the validation sweep and reproduce the saved winner on an unseen profile."""),
            new_code_cell(_setup_cell()),
            new_code_cell(r"""from IPython.display import Image, display
display(Image(filename=str(ROOT / 'reports/figures/arch_collaborative_hybrid_workflow.png')))"""),
            new_code_cell(r"""from src.evaluation.splits import chronological_rating_split
r = pd.read_parquet(DATA / 'ratings.parquet')
train, val, test = chronological_rating_split(r)
print('Train, validation, test:', len(train), len(val), len(test))
for before, after in [(train, val), (val, test)]:
    latest = before.groupby('userId').timestamp.max()
    earliest = after.groupby('userId').timestamp.min()
    assert (latest.loc[earliest.index] < earliest).all()"""),
            new_code_cell(r"""import joblib
from src.models.profile import unit_range
from src.evaluation.ratings import ranking_cases
grid = pd.read_csv(COMP/'ratings_tuning.csv').query("model_name == 'hybrid'").copy()
grid['alpha'] = grid.parameters.map(lambda p: json.loads(p)['alpha'])
display(grid[['alpha','ndcg@10','precision@10','catalog_coverage@10']])
winner = joblib.load(MODELS/'profile_hybrid.joblib')
uid, history, targets = ranking_cases(pd.concat([train,val]),test,4)[0]
alpha = winner.params['alpha']
scores = alpha*unit_range(winner.cf.scores(history,uid)) + (1-alpha)*unit_range(winner.content.scores(history))
assert np.allclose(scores,winner.scores(history, uid))
picks = winner.recommend(history,user_id=uid)
assert not set(dict(picks)).intersection(history)
display(pd.DataFrame([(i, s, i in targets) for i,s in picks], columns=['movieId','score','held_out_positive']))"""),
            new_markdown_cell(r"""## Observations and conclusion

The 0.65 collaborative weight gave the highest validation NDCG@10. A weight of 0.8 was close. This is a choice for this split without a claim of statistical significance. Min–max scaling makes the component scores comparable within a profile."""),
        ],
        "09_model_evaluation.ipynb": [
            new_markdown_cell(r"""# 09 · Model evaluation and tuning

Evaluate all test users with eligible positive interactions, show separate proxy metrics and verify a published result by replaying the fitted model."""),
            new_code_cell(_setup_cell()),
            new_code_cell(r"""from src.evaluation.splits import chronological_rating_split
r = pd.read_parquet(DATA / 'ratings.parquet')
train, val, test = chronological_rating_split(r)
print('Train, validation, test:', len(train), len(val), len(test))
for before, after in [(train, val), (val, test)]:
    latest = before.groupby('userId').timestamp.max()
    earliest = after.groupby('userId').timestamp.min()
    assert (latest.loc[earliest.index] < earliest).all()"""),
            new_code_cell(r"""import joblib
from src.evaluation.ratings import ranking_cases, evaluate_ranker
catalog = pd.read_parquet(DATA/'catalog.parquet')
cases = ranking_cases(pd.concat([train,val]),test,4)
genres = {m:set(g) for m,g in zip(catalog.movieId,catalog.genres_list)}
table = pd.read_csv(COMP/'ratings_comparison.csv')
display(table.sort_values('validation_ndcg',ascending=False))
model = joblib.load(MODELS/'profile_hybrid.joblib')
result = evaluate_ranker(model,cases,genres,test)
assert np.isclose(result['ndcg@10'], table.loc[table.selected,'ndcg@10'].item())
print('Replayed hybrid:', result)
from IPython.display import Image
for name in ['ratings_tuning','ratings_comparison']:
    display(Image(filename=str(FIG/(name+'.png')),width=900))"""),
            new_markdown_cell(r"""## Independent question · Which items resemble a seed film?"""),
            new_code_cell(r"""print('--- TF-IDF Tuning ---')
display(pd.read_csv(ROOT / 'reports/model_comparison/tfidf_tuning.csv'))
print('--- LSA Tuning ---')
display(pd.read_csv(ROOT / 'reports/model_comparison/lsa_tuning.csv'))"""),
            new_code_cell(r"""from IPython.display import Image, display
display(Image(filename=str(ROOT / 'reports/figures/model_comparison.png')))
display(Image(filename=str(ROOT / 'reports/figures/hyperparameter_tuning_tfidf.png')))
display(Image(filename=str(ROOT / 'reports/figures/credits_model_comparison.png')))"""),
            new_markdown_cell(r"""## Observations and conclusion

Hybrid leads test NDCG@10, but TF-IDF has greater catalog coverage. Rating estimates from SVD have a separate scale. The series comparison uses 16 held-out series and gives lexical matching a structural advantage. Avoid comparing its scores numerically with ratings scores."""),
        ],
        "10_final_model_selection.ipynb": [
            new_markdown_cell(r"""# 10 · Final model selection

Verify the validation decision, load the deployed artifacts and demonstrate an explanation for a session."""),
            new_code_cell(_setup_cell()),
            new_code_cell(r"""manifest = json.loads((ROOT / 'reports/metrics/model_metrics.json').read_text())
print(json.dumps(manifest['selected_production_model'], indent=2))
print('\nSelected Credits Model:')
print(json.dumps(manifest['selected_credits_model'], indent=2))"""),
            new_code_cell(r"""art_dir = ROOT / 'artifacts'
rows = []
for p in sorted(art_dir.rglob('*')):
    if p.is_file():
        rows.append({'artifact': str(p.relative_to(ROOT)), 'size_kb': round(p.stat().st_size / 1024, 1)})
display(pd.DataFrame(rows))"""),
            new_code_cell(r"""from src.recommendation.service import RecommendationService
table = pd.read_csv(COMP/'ratings_comparison.csv')
winner = table.loc[table.validation_ndcg.idxmax()]
svc = RecommendationService()
assert winner.model_name == svc.profile_model.kind
display(winner)
response = svc.recommend_personalized([1,2571], top_n=5)
print(response['note'])
display(pd.DataFrame(response['recommendations'])[['display_title','ranking_score','explanation']])
print('Series retrieval:', svc.recommend_similar(1,top_n=1)['recommendations'][0]['display_title'])"""),
            new_code_cell(r"""from IPython.display import Image, display
display(Image(filename=str(ROOT / 'reports/figures/quality_vs_speed_tradeoff.png')))"""),
            new_markdown_cell(r"""## Observations and conclusion

Deploy the hybrid for eligible favorites and weighted TF-IDF for item search. An empty profile uses rating counts and unsupported favorites use content. The hybrid improves observed ranking at the cost of narrower coverage than pure TF-IDF. These are historical, per-user results and cannot establish future satisfaction."""),
        ],
    }


def main() -> None:
    specs = _build_notebooks()
    for name, cells in specs.items():
        nb = new_notebook(
            cells=cells,
            metadata={
                "kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
        )
        out_path = NB_DIR / name
        print(f"Executing {name}...")
        client = NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}})
        client.execute()
        nbformat.write(nb, out_path)
        print(f"  ✓ Executed & saved {out_path.name}")

    # Copy data dictionary to root of presentation_assets too
    dd_src = ROOT / "reports/presentation_assets/04_data_dictionary.csv"
    if dd_src.exists():
        shutil.copy2(dd_src, ROOT / "reports/presentation_assets/data_dictionary.csv")


if __name__ == "__main__":
    main()
