# Handover audit · 24 December 2026

This is the state observed **before continuation**. See [implementation progress](IMPLEMENTATION_PROGRESS.md) for subsequent changes.

## Where the previous work stopped

The last real ML milestone was phase 5, followed by content-only tuning, evaluation, serving and presentation work from phases 7–12. Phases 6–8 had no behavioral pipeline. The old progress checklist overstates completion. The original prototype audit in `00_existing_project_audit.md` predates these changes.

Git was on main at 3a65c85 (dev container), following 72a73ee (UI), 95cdc49 (README) and 1358c46 (prototype). No staged changes. Six tracked files differed including both entry points, README, requirements, ignore rules and dev container. The modular upgrade was untracked, including app/, config/, src/, scripts/, tests/, docs/, notebooks/, reports/, experiments/, manifests, packaging and environment example. No reset or checkout performed. Only movies.csv was tracked as data. The virtual environment, credits, Parquet and joblib binaries were local and ignored.

| Component | Current status | Evidence | Remaining work |
|---|---|---|---|
| Dataset integration | Partially completed | Root movies.csv (9,742) and credits.csv (45,476), empty data/raw. Discovery and filesystem agree. None of metadata, keywords, either links or ratings file present. | Acquire compatible public companion data if possible, validate and join via links only. |
| Data understanding | Completed and verified | Notebook 01, dictionary and validation JSON describe both sources and 2,796 overlapping integer keys. Overlap alone does not establish a match. | Extend to new files. |
| EDA | Partially completed | Notebook 02 and nine saved EDA plots cover genres, year, cast, directors and quality. | Ratings, sparsity, richer numeric analysis and live dashboard. |
| Preprocessing | Partially completed | Both Parquets readable. 45,432 unique credits. Tests exercise malformed input and duplicates. Optional metadata code lacks links and ratings ingestion. Cast counts estimated from string patterns. | Correct counts, validate optional schemas and keys, produce integrated data and logs. |
| Feature engineering | Partially completed | Five MovieLens TF-IDF ablations, separate credits tokens. | Compare richer signals under a common task. |
| Model development | Partially completed | Loaded and queried all 10 joblibs. Seven MovieLens and three credits indexes. Popularity uses recency. CF, factorization and hybrid only ran on fixtures. | Train on real observations, exclude all seen items during fusion. |
| Hyperparameter tuning | Partially completed | Six TF-IDF and four LSA rows. Same proxy queries reused in final table. | Separate validation, tune neighbors, features, factors and fusion. |
| Model evaluation | Partially completed | 254 title-derived queries, 51 series. Weighted TF-IDF MRR@10 0.9209, NDCG@10 0.7880, Hit@10 0.9803 (card incorrectly says 0.9209). Cast-only director Hit@10 0.3100 on 300 queries. Full credits indexes include director. | Keep proxy results separate and evaluate unseen user ratings. |
| Model selection | Partially completed | Selected TF-IDF artifacts are hardcoded in service and benchmark. | Make selection validation-driven, verify serving parity. |
| Experiment tracking | Partially completed | Ten JSON runs, JSONL and CSV, no MLflow store. Nine of ten artifact paths do not exist under logged names. Tracker reset deletes past runs. | Preserve history, correct references, log tuning and versions. |
| Backend | Partially completed | Live Uvicorn health and Toy Story → Toy Story 2 returned HTTP 200. TestClient passed. Poster URL always null and no behavioral model loaded. | Integrate details, posters, rankings and selected model. |
| Frontend | Partially completed | Streamlit health ok and all six pages rendered without AppTest exceptions. Search button stores a seed ignored by recommendation selector. Static counts and missing-data text. | Repair navigation, ratings and data views, responsive cards. |
| Testing | Partially completed | Python 3.11.17, 12 passed in 4.45 s with socket access. Initial sandbox API test stalled and server bind was denied. | Cover full pipeline, leakage, real inference and UI flows. |
| Documentation | Partially completed | Reviewed README, docs, scripts and presentation text. Setup assumes ignored data. Claimed automatic activation and poster key support absent in code. | Reconcile with verified behavior and reproducible setup. |
| Presentation assets | Partially completed | 10 notebooks have executed cells and outputs without saved errors. 07–08 only demonstrate fixtures. 20-slide plan, script, 55 Q&As and screenshot checklist exist. | Replace stale claims, add training results, refresh figures, run notebooks. |

No failed experiment records were preserved. Deferred models have N/A rows. The ratings evaluation flag is hardcoded false even if files are added. The configuration and presence of class definitions were insufficient evidence of integration.

## Priorities

1. Preserve the working content pipeline and logs. Obtain missing public inputs, validate joins and quantify exclusions.
2. Establish independent validation and test conditions. Fit, tune, compare, track and persist real recommendation models.
3. Route serving through verified artifacts and complete discovery, explanations and dashboards.
4. Re-execute notebooks, refresh reports and academic materials, test the integrated application and record limitations.
