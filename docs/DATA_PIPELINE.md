# Data pipeline and lineage

## Reproducible inputs

The original [MovieLens](https://grouplens.org/datasets/movielens/latest/) movies.csv remains in the root. The local credits file was supplied before handover. Five companion CSVs were acquired from [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset). Run `python scripts/fetch_data.py` to download missing Kaggle files and verify all six hashes in `config/kaggle.sha256`. If the public API is unavailable, extract precisely the following Kaggle CSVs into `data/raw/`. The loader checks that directory before the root. Keep one version of each.

| Input | Rows × columns | Treatment |
|---|---:|---|
| movies.csv | 9,742 × 3 | Keep all IDs, flag 10 duplicate-title rows, convert 34 genre placeholders to empty lists and retain 12 unknown years. |
| credits.csv | 45,476 × 3 | Keep the longest combined cast and crew payload per ID, giving 45,432 rows. Parse billing order and crew jobs. |
| movies_metadata.csv | 45,466 × 24 | Drop 3 malformed keys and 30 additional duplicate rows. Keep 45,433 records. Treat zero budgets and revenues as missing. |
| keywords.csv | 46,419 × 2 | Remove 987 extra rows. Extract distinct names per TMDB ID. |
| links.csv | 45,843 × 3 | Full bridge. Exclude null or invalid keys. |
| links_small.csv | 9,125 × 3 | Cross-check common mappings when all IDs are present. Fallback bridge if full file is absent. |
| ratings_small.csv | 100,004 × 4 | Keep 97,243 events in the original catalog and 7,063 rated titles. |

The full ratings.csv was intentionally omitted. If supplied alone, the loader reads chunks and retains IDs 1–1,000 as a bounded cohort. Only the small-file workflow has been verified end to end. The ten teaching notebooks target that exact snapshot.

## Integrity checks

Run `python scripts/validate_data.py` and `python scripts/run_preprocessing.py`. The validation report records schemas, null counts and full file hashes. The processed manifest records which files were built. Training rejects changed raw fingerprints.

MovieLens movieId 1 maps to TMDB 862 (Toy Story). Direct matching of integers would connect unrelated films. The integrated catalog uses the links table, enforces unique MovieLens keys and requires agreement between numeric IMDb IDs and metadata's tt-prefixed IMDb IDs. The 9,586 bridge rows for this catalog yield 9,544 candidates present in metadata. Nineteen disagree on IMDb ID. The left join preserves 217 movies without verified enrichment. Credits and keywords join only on TMDB IDs.

Nested payloads use literal parsing with JSON fallback. Malformed lists become empty. Credits retain five billed actors and all distinct directors, with bounded supporting roles. Search strips punctuation and restores trailing articles when possible. Missing years stay nullable. The ratings cleaner checks positive integral IDs and timestamps, accepts half-star steps from 0.5 through 5 and keeps the earliest event per user and film. All 2,761 lost events here are outside movies.csv.

Inspect [cleaning summary](../reports/presentation_assets/07_preprocessing_summary/cleaning_summary.csv), [data dictionary](../reports/presentation_assets/04_data_dictionary.csv) and [validation report](../data/interim/dataset_validation_report.json). EDA uses the full cleaned sample. Discovery means and counts use only train plus validation.
