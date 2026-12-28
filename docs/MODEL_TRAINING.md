# Training and experiment tracking

Run the [README workflow](../README.md) in order. After preprocessing, `python scripts/run_experiments.py` caps numerical library threads at one, fixes seed 42, compares the models and refreshes the manifest. The reference batch includes 61 JSON records.

| Stage | Records | Search |
|---|---:|---|
| Ratings validation | 28 | Popularity, item CF, four user neighborhoods (10/30/60/100), three SVD ranks (12/32/64), two BoW profiles, ten TF-IDF profiles, LSA at 32/96 and five interior blend weights. |
| Ratings test | 8 | One refitted finalist per family. |
| Similar-movie validation | 15 | Five feature sets, six TF-IDF configurations and four LSA dimensions. |
| Item retrieval diagnostics | 7 | Recency, genre and weighted BoW/TF-IDF, KNN check and latent retrieval. |
| Credits diagnostics | 3 | Cast-only TF-IDF and two full crew indexes. |

The search spaces are defined in `src/evaluation/ratings.py` and `benchmark.py`. The YAML controls paths, seed, split ratios, relevance threshold, fusion weights and sample sizes. Explicit grid entries supersede default model options. Single-family results provide the pure endpoints of the hybrid search.

## Evidence and screenshots

Under Model Performance open Experiments and choose test_hybrid. Capture the run ID, dataset versions, duration, metrics and artifact path together. The Tuning tab shows validation scores. The Ratings tab shows test outcomes. JSONL and CSV summaries append on rerun. Per-run JSON is grouped by UTC batch. The current batch ID is in `reports/metrics/model_metrics.json`. Duration is fitting time, excluding ranking and serialization. Tuning rows reference shared result tables and finalists reference joblibs.

The ten inherited JSON records remain accessible in the root of experiments with corrected logical paths. The legacy_20261223 folder preserves the original records including their broken paths. The binaries and latest comparison tables are refreshed on rerun. Historical metrics persist, but the filenames do not preserve old weights. The recorded Git HEAD predates uncommitted work. Archive the source, config, inputs, batch, reports and artifacts together for an immutable submission.
