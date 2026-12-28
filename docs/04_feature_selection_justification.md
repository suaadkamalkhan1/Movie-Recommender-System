# Feature decisions

## Single-film retrieval

Clean title, repeat prefixed genres twice and add decade. The validation ablation at 10,000 features and 1–2 grams shows title-only series NDCG@10 of 0.8500 but genre alignment of only 0.2279. Genre-only alignment reaches 0.9581 while diversity is 0.0394. Weighting genre, retaining title and adding decade trade some lexical recall for category and era consistency. A second grid on that representation selected 5,000 unigrams, sublinear term frequency and no stop list. It achieved 0.7189 on the specified validation composite. This staged search does not prove global optimality.

## User profiles

All rows use the same fitting interactions and eligible validation users. The first five configurations fix 10,000 unigrams and two genre repeats.

| Attributes | Validation NDCG@10 |
|---|---:|
| Basic title, genres, decade | 0.018513 |
| Basic + overview and keywords | 0.009316 |
| Basic + top cast and directors | 0.017926 |
| Basic + both additions (rich) | 0.015531 |
| Rich + language | 0.014790 |
| Rich with unigrams and bigrams | **0.018530** |

The improvement over basic unigrams is tiny. Adding text alone can dilute a short title or genre cue. The rich bigram variant won the tested grid by the preset criterion. It enters the deployed blend alongside item cosine. Genre, cast and keyword tokens repeat twice and directors three times. Log TF reduces the effective weight of repeats. Keywords and names are collapsed and prefixed by role. ASCII normalization can lose non-Latin names and conflate spellings.

Movie IDs identify records. Posters are visual aids. Runtime is for display. Budget and revenue concern financial scale and may reflect later outcomes. TMDB popularity and vote totals are snapshot aggregates, so the behavioral model only uses past user interactions. Year becomes decade to avoid extremely narrow exact-year groups. Crew beyond directors is used for the separate collaboration lookup.

See [ratings features](../reports/presentation_assets/08_feature_selection/ratings_features.csv) and [series ablations](../reports/presentation_assets/08_feature_selection/feature_selection_comparison.csv).
