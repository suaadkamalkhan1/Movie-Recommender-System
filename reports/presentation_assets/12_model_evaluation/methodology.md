# Evaluation methodology

## Personalized ranking

Use the fixed historical MovieLens catalog. Filter events to this catalog and deduplicate pairs before splitting. Sort separately per user. Choose the timestamp boundaries closest to 70% and 85% that leave nonempty later partitions. Ties never cross a boundary. Users with fewer than five events or fewer than three distinct timestamps stay in training. This is a per-user replay. A different user's later activity can enter an earlier prediction, and the static catalog can include later titles. It does not estimate a global future launch.

| Phase | Fitted events | Held-out events | Candidate items before exclusions | Cold events excluded from ranking | Eligible users |
|---|---:|---:|---:|---:|---:|
| Validation | 68,053 | 14,587 | 5,976 | 594 | 646 |
| Test | 82,640 | 14,603 | 6,495 | 684 | 647 |

Every model ranks the entire fitted movie universe minus all films the user has already rated, including dislikes. No sampled negatives. Relevant items have held-out rating ≥ 4 and occur in the fitted universe. Rank users with at least one such item and weight users equally. Unobserved items have zero measured gain and may include films the user would enjoy. Profiles weight positive history by max(stars − 3, 0). Centered SVD uses all rated residuals. Zero-signal profiles can fall back to counts.

Fit vectorizers, latent factors, normalized CF matrices and popularity only on the fitting partition and its films. Exclude snapshot popularity, vote aggregates and financial outcomes from profiles. Validation NDCG@10 selects each family configuration, the CF and content components for fusion, then the overall winner. Ties retain the first tested option. Freeze choices, refit with validation included and evaluate each finalist on test. Test replay checks correctness without reselecting parameters.

## Measures

For the first K unique predictions and binary relevant set R, precision is hits divided by K and recall is hits divided by |R|. Hit rate averages the indicator of at least one hit. Reciprocal rank is 1 divided by the first hit position, or zero. DCG sums relevant gains discounted by 1/log₂(rank + 1). Divide by ideal DCG for min(K, |R|) positives to obtain NDCG. Report these at K = 5 and 10. NDCG@10 prioritizes early relevant hits while crediting additional relevant titles.

Coverage@10 divides distinct recommended IDs by the fitted universe. ILD@10 averages pairwise genre Jaccard distance within each top ten. Empty genre unions use similarity zero. Mean and p95 wall time include scoring and ranking per eligible profile, excluding disk loading, UI and explanations. Matrix MiB counts array and sparse buffers, excluding Python overhead. Artifact size is compressed joblib size. Hybrid fit cost sums the two component fits.

Only SVD predicts stars. Its RMSE is the square root of mean squared residual. MAE averages absolute residuals. Evaluate all 14,603 test events, including cold items using the user's fitted mean. An unknown user receives the global mean. Known predictions are clipped to 0.5–5. Scores from other models have no star interpretation.

## Independent retrieval diagnostics

- Rule-based title matching defines 51 series. Seed 42 separates 35 series (172 queries) for validation and 16 (82 queries) for reporting. All catalog items remain indexed. The comparison score on validation weights NDCG@10 at 0.55, genre alignment at 0.30 and decade alignment at 0.15. The weights are a design choice. Two disjoint random samples of 500 catalog queries measure alignment, diversity and coverage. Latency and KNN overlap use 100 random queries. Labels favor matching words, and the inherited project had previously inspected all series. This is a diagnostic holdout, weaker evidence than new user ratings.
- The credits task samples 300 eligible films with cast and a director credited on at least three cast-bearing films. The first eligible director defines targets for multi-director queries. Only the cast-only model withholds director tokens. Full crew retrieval includes the answer and serves as a lookup check.
- No confidence interval or randomized online trial was performed. Small score differences may be sampling noise.
