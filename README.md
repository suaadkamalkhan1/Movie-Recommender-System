# CineMatch · Movie recommender

CineMatch answers two questions. **Personalized Picks** ranks unseen films from a viewer’s ratings. **Similar Movies** finds neighbors for one title, including films with no rating history. The Streamlit app and FastAPI backend share a Python service and load saved CPU models.

![CineMatch discovery page](reports/presentation_assets/16_application_screenshots/cm-home.png)

## Start on this machine

Run each process in a separate terminal from the project root. The UI can run independently of the API.

```bash
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
.venv/bin/python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Open [CineMatch](http://127.0.0.1:8501) and [API docs](http://127.0.0.1:8000/docs). The TMDB tab in **Recommendations** searches the larger credits index by title or ID. Search for *The Matrix* in Home & Discovery, open its details and add it to favorites. Under **Personalized Picks**, expand a recommendation to inspect the two score contributions. **Model Performance → Experiments** displays the actual run IDs, settings and metrics. **Dataset Analysis** shows rating activity, sparsity and film distributions.

## Reproduce from a clean checkout

Use Python 3.11. The repository includes MovieLens `movies.csv`. Large CSVs, processed Parquet files and trained joblibs are local and ignored. The fetcher downloads missing files from [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) and checks their SHA-256 hashes. It accepts the existing root `credits.csv`. For manual setup, see [data pipeline](docs/DATA_PIPELINE.md).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c config/constraints-py311.txt -e ".[dev]"
python scripts/fetch_data.py
python scripts/validate_data.py
python scripts/run_preprocessing.py
python scripts/run_experiments.py
python scripts/generate_visualizations.py
python scripts/build_notebooks.py
python -m pytest
python scripts/smoke_test.py
```

The current environment passed 25 tests. All ten notebooks ran in fresh kernels. Some integration tests skip if models are missing, so build the artifacts first. The full workflow uses the small ratings file. CPU timings and peak memory are machine-dependent. Restart both processes after rebuilding.

## Held-out recommendation results

From [ratings_comparison.csv](reports/model_comparison/ratings_comparison.csv) on 647 eligible users. All ranking columns use K = 10. Validation determined the winner before the refit on train plus validation.

| Model | Validation NDCG | Test NDCG | Precision | Recall | Hit rate | MRR | Coverage | ILD | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid** | **.1171** | **.0992** | .0665 | .0975 | .4312 | .1807 | .0973 | .7375 | 1.351 |
| Item CF | .1013 | .0909 | .0614 | .0861 | .3833 | .1728 | .0767 | .7921 | .520 |
| User CF | .1008 | .0932 | .0652 | .0915 | .4019 | .1692 | .0505 | .7938 | .912 |
| Centered SVD | .0726 | .0605 | .0400 | .0570 | .2937 | .1261 | .0811 | .7864 | .258 |
| Rating-count popularity | .0639 | .0549 | .0388 | .0538 | .2519 | .1057 | .0169 | .7919 | .149 |
| TF-IDF | .0185 | .0136 | .0097 | .0155 | .0788 | .0239 | .1877 | .5866 | .927 |
| Bag of words | .0138 | .0103 | .0073 | .0103 | .0680 | .0222 | .1412 | .2459 | .493 |
| LSA | .0107 | .0068 | .0051 | .0088 | .0433 | .0106 | .1586 | .5397 | .292 |

The hybrid blends item-based CF (65%) with normalized TF-IDF profile scores (35%). It had the strongest validation ranking and improved test hit rate over popularity. Pure TF-IDF surfaced a wider set of items. Only centered SVD predicts explicit stars, with RMSE **0.9599** and MAE **0.7332** over 14,603 test events.

For **similar movies**, weighted TF-IDF achieved **0.7947 NDCG@10** and **0.9049 MRR@10** on 82 queries in 16 held-out series. Title overlap favors this proxy. Do not compare it with user preference scores. Cosine KNN checks retrieval on the same vectors. For **credits**, the cast-only index retrieved another title by the target director in 31% of 300 queries. Full crew lookup includes director tokens.

## Scope

The 9,742-title [MovieLens](https://grouplens.org/datasets/movielens/latest/) catalog has 9,525 verified metadata matches. A separate TMDB index covers 45,432 credit records. Of 100,004 Kaggle small-sample ratings, 97,243 match the catalog across 671 users. Offline ranking uses per-user chronological partitions and warm items. There is no single global time cutoff. Poster requests use MetaHub and TMDB when online. Cards have local fallbacks.

## Project map

```text
app.py, main.py                   Streamlit entry and legacy Python interface
app/{backend,frontend}/          FastAPI, schemas, cards and dashboards
config/                          settings, input hashes and tested dependencies
data/{raw,interim,processed}/    downloads, validation, typed exports
src/{data,features,models}/      preprocessing, features and fitted algorithms
src/{evaluation,recommendation,utils}/  benchmarks, service and tracking
artifacts/{models,vectorizers,indexes}/  local models and production manifest
experiments/                     per-run JSON, JSONL history and CSV summary
notebooks/                       ten executed notebooks, 01 to 10
reports/{figures,metrics,model_comparison,presentation_assets}/
scripts/, tests/, docs/          reproduction, checks and academic documentation
```

See the [handover audit](docs/HANDOVER_AUDIT.md), [progress](docs/IMPLEMENTATION_PROGRESS.md), [report](docs/PROJECT_REPORT.md), [methodology](docs/EVALUATION_METHODOLOGY.md), [model card](docs/MODEL_CARD.md), [training guide](docs/MODEL_TRAINING.md) and [deployment guide](docs/DEPLOYMENT_GUIDE.md). Open the 20-slide deck as a [standalone PDF](reports/presentation_assets/CineMatch.pdf) or [local HTML](reports/presentation_assets/slides.html). The [presentation kit](reports/presentation_assets/) includes a 20-slide outline, speaker notes, viva practice, screenshots and figures.

Data credits go to GroupLens Research, the Kaggle dataset publisher and TMDB. This educational project is independent of TMDB.
