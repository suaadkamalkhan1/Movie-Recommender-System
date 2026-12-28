# CineMatch · 20-slide outline

Present the [standalone PDF](CineMatch.pdf) or open [slides.html](slides.html) in a browser and use the arrow keys. Keep the presentation folder intact for HTML.

| Slide | Title | Main points | Figure |
|---:|---|---|---|
| 1 | CineMatch | Two ways to discover a film · Find a neighbor for one title · Rank unseen films from a history | [View](16_application_screenshots/cm-home.png) |
| 2 | The research question | Can ratings and content improve the top ten? · Compare against a popularity baseline · Fit within an 8 GB CPU laptop | Discussion |
| 3 | A shared application core | Streamlit and FastAPI share one service · Training happens offline · Saved models serve both interfaces | [View](15_application_architecture/arch_system_architecture.png) |
| 4 | Seven input files | 9,742 MovieLens titles · 45,476 raw TMDB credits · 100,004 small-sample ratings | Discussion |
| 5 | Verify the film first | MovieLens 1 → TMDB 862 · IMDb tt0114709 verifies Toy Story · 9,525 verified matches | [View](07_preprocessing_summary/arch_data_pipeline.png) |
| 6 | Genres and release dates | Drama appears 4,361 times · Film-Noir appears 87 times · 12 missing catalog years | [View](06_eda_visualizations/eda_genre_distribution.png) |
| 7 | The people behind films | Median cast size is ten · Keep five billed actors · Retain distinct directors | [View](06_eda_visualizations/eda_top_actors.png) |
| 8 | Sparse interactions | 97,243 matched ratings · 671 users × 7,063 rated titles · 97.95% of cells unobserved | [View](06_eda_visualizations/eda_ratings.png) |
| 9 | Avoid future information | Vote volume tracks popularity · Spearman correlation ≈ 0.894 · Use past rating counts for the baseline | [View](06_eda_visualizations/eda_metadata_correlation.png) |
| 10 | Cleaning and exclusions | 44 extra credit records removed · 34 placeholder genres cleared · 2,761 out-of-catalog events excluded | [View](07_preprocessing_summary/preprocessing_before_after.png) |
| 11 | Feature experiments | Basic, plot, people and combined text · Language tested separately · Genre repeats and n-grams tuned | [View](08_feature_selection/ratings_features.png) |
| 12 | Similar-film retrieval | Sparse cosine on weighted TF-IDF · KNN checks the same representation · LSA projects text to latent coordinates | [View](09_model_architectures/arch_content_based_workflow.png) |
| 13 | Behavioral models | Item cosine and user neighbors · Centered SVD for explicit stars · Hybrid scores on the same movies | [View](09_model_architectures/arch_collaborative_hybrid_workflow.png) |
| 14 | Chronological validation | 68,053 training interactions · 14,587 validation interactions · 14,603 held-out test interactions | Discussion |
| 15 | Choose on validation | 30 user neighbors and 32 SVD factors · 65% item CF and 35% TF-IDF · Hybrid validation NDCG@10 = 0.1171 | [View](11_hyperparameter_tuning/ratings_tuning.png) |
| 16 | Rank unseen favorites | 647 eligible test users · Hybrid NDCG@10 = 0.0992 · Popularity NDCG@10 = 0.0549 | [View](13_model_comparison/ratings_comparison.png) |
| 17 | What the proxies measure | 82 queries across 16 held-out series · TF-IDF series NDCG@10 = 0.7947 · Cast-only director Hit@10 = 0.3100 | [View](13_model_comparison/credits_model_comparison.png) |
| 18 | Serving trade-offs | Hybrid mean retrieval 1.35 ms · 4.82 MiB of matrix buffers · 9.73% test catalog coverage | [View](16_application_screenshots/cm-dashboard.png) |
| 19 | Live walkthrough | Search The Matrix · Add a favorite and inspect the score · Open Dataset Analysis and Experiments | [View](16_application_screenshots/cm-data.png) |
| 20 | Where the evidence ends | A historical, warm-item evaluation · Per-user time boundaries · Study cold films and global time windows | Discussion |
