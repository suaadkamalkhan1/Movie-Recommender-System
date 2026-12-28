# CineMatch · Project report

Muhammad Shaheer Tariq · December 2026

## Research question

Does combining a viewer’s past favorites with film content improve the ranking of unseen favorites on a CPU budget? A second goal is useful similar-film discovery when no behavioral history exists. The original prototype indexed genre labels with a dense all-pairs matrix. The inherited upgrade replaced that operation with sparse retrieval but evaluated only structural proxies. The [handover audit](HANDOVER_AUDIT.md) records that baseline.

## Data and methods

The [pipeline](DATA_PIPELINE.md) verifies seven source files, cleans nested roles, enriches the MovieLens catalog through explicit links and retains 97,243 rating events. Observed feedback fills about 2.05% of the user by rated-film matrix. The median film has four ratings. This supports sparse storage and a minimum of 20 historical votes on the top-rated page. This display threshold is a design choice. The [EDA](02_eda_findings.md) distinguishes sample coverage from market trends.

A user history becomes a weighted profile. Item CF multiplies normalized film vectors by a profile in user space, avoiding a dense item similarity matrix. User CF sums neighbors’ ratings weighted by cosine affinity. Centered sparse SVD learns user and item factors for ranking and star prediction. TF-IDF represents lexical similarity, while LSA reduces text vectors to latent coordinates. The hybrid rescales the two components within each profile and blends them over the same candidate universe. [Feature experiments](04_feature_selection_justification.md) quantify the effects of language, people and plot terms.

## Evaluation and interpretation

The [protocol](EVALUATION_METHODOLOGY.md) uses chronological blocks per viewer, with all previously rated titles excluded. Optimize validation NDCG@10 and refit one choice per family before testing. The test ranking covers 647 eligible users. Coverage measures distinct fitted titles surfaced across users. ILD describes genre variation within lists.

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

All ranking columns above use K = 10. The [full comparison](../reports/model_comparison/ratings_comparison.csv) also gives K = 5, training durations, p95 latency and index memory. Centered SVD scored 0.959875 RMSE and 0.733226 MAE on all test ratings. Explicit error concerns stars. It cannot be used to order the other ranking methods.

The hybrid improves mean NDCG by 0.0442 over popularity and 0.0059 over the strongest single model on test. A likely mechanism is that behavioral similarity narrows the field while content distinguishes close candidates. The test remains observational. User CF had greater genre diversity, while text profiles reached more distinct titles. The [deployment decision](10_final_model_selection.md) prioritizes ranking utility.

## Application and verification

The fitted service powers FastAPI and Streamlit. The catalog offers name search, rating and genre discovery, film details, explanations and session profiles. Model Performance exposes run records and Dataset Analysis shows the underlying evidence. The CPU comparison completed in 80.15 seconds, peaking around 582 MiB RSS. Preprocessing peaked around 1.12 GiB. Measurements cover those processes individually.

All 25 automated tests passed, including replay of the hybrid test metrics. All ten notebooks produced outputs. Browser checks covered desktop and mobile. Warm-only ranking, retrospective per-user splits, limited language normalization, a historical catalog and no randomized user trial constrain interpretation. A future study should measure cold-item results separately and repeat selection across global time windows.
