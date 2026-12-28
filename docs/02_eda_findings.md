# What the data show

| Observation | Interpretation |
|---|---|
| Drama appears in 4,361 movies and Comedy in 3,756. Film-Noir appears in 87. | Genres overlap. Common labels have limited power to distinguish two titles. |
| Parsed MovieLens years span 1902–2018, with 12 missing. TMDB dates span 1874–2020, including 40 after July 2017. | Use the observed dates. Increased counts in recent decades can reflect sampling. |
| Median credit counts are 10 cast and 6 crew. After deduplication 2,414 films lack cast and 887 lack a director. | A cast-only representation misses some films. Limiting to five billed actors trades completeness for smaller, more focused vectors. |
| John Wayne appears in the top five on 107 films. John Ford has 68 directing credits. | Credit frequency describes this catalog. It cannot establish audience preference. |
| 8,186 of 9,525 enriched catalog rows have English as original language. | A language feature may encourage concentration in an already dominant group. |
| Vote count and popularity have Spearman correlation 0.894. Budget and revenue have correlation 0.710 on available pairs. | Observational correlations are subject to selection bias. Only 8,880 positive budgets and 7,398 positive revenues remain. |
| Mean rating is 3.5495 and the modal value is four stars (28,063 events). Median user history is 70 and median rated title has four events. | A threshold of four defines a clear positive. Sparse films and highly active raters make raw averages noisy. |
| 97,243 events in 671 × 7,063 rated positions imply 97.948% unobserved cells. | Sparse storage is appropriate. Users with no eligible positives do not contribute to the ranking average. |

See notebook 02, the [descriptive tables](../reports/presentation_assets/05_data_understanding/) and [figures](../reports/presentation_assets/06_eda_visualizations/). The metadata correlations use available pairs and exclude zero votes when interpreting mean ratings.
