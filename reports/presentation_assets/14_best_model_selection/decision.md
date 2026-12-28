# Deployment decision

## Personalized Picks

The highest validation NDCG@10 was **0.117110** at collaborative weight 0.65. Item cosine alone scored 0.101302 and the best text profile 0.018530. A weight of 0.80 scored 0.116714, so the precise optimum is uncertain. The decision was frozen before test evaluation.

On 647 eligible users, the hybrid reached **0.099155 test NDCG@10**, followed by user CF (0.093236) and item CF (0.090899). Its top ten included at least one held-out favorite for 279 users. Shared rating patterns provide a strong signal and content similarities can reorder near neighbors toward familiar themes. This is a plausible explanation for the improvement. An online trial would be needed to measure satisfaction.

The trade-off is coverage. The hybrid reached 9.73% of eligible movies, ahead of item CF at 7.67% but below TF-IDF at 18.77%. Its mean profile query took 1.3514 ms, p95 2.1069 ms, and its index buffers used 4.8184 MiB. The compressed artifact is 3.0227 MiB. Explanation generation, HTTP and rendering add time.

## Single-seed and credits searches

Weighted TF-IDF had the best independent validation composite among distinct catalog retrieval options (0.718925). It matched sparse cosine KNN on held-out series NDCG@10 (0.7947) and had lower mean latency (0.925 versus 2.190 ms). LSA was faster at 0.243 ms with wider coverage but lower series NDCG (0.2485). Title matching contributes directly to this proxy.

The separate credits explorer retains the inherited TF-IDF collaboration lookup to discount frequent names. Both full crew variants see directors. BoW obtains higher same-director MRR (0.9305 versus 0.8864) on this circular lookup, so these figures cannot select a general preference model. Cast-only Hit@10 is 0.3100 when directors are withheld.

See the [production manifest](../../../artifacts/indexes/production_manifest.json) and [comparison](../../model_comparison/ratings_comparison.csv).
