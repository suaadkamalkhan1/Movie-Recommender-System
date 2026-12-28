# Dataset overview

| Source | Shape | Use |
|---|---:|---|
| MovieLens movies.csv | 9,742 × 3 | Catalog keys, titles and genres |
| Kaggle credits.csv | 45,476 × 3 | Actors and creative roles for 45,432 unique films |
| movies_metadata.csv | 45,466 × 24 | 45,433 valid unique metadata records |
| keywords.csv | 46,419 × 2 | Named themes on 45,432 keys |
| links.csv | 45,843 × 3 | Main MovieLens, IMDb and TMDB crosswalk |
| links_small.csv | 9,125 × 3 | Verify common mappings |
| ratings_small.csv | 100,004 × 4 | 97,243 catalog interactions across 671 users and 7,063 films |

Use MovieLens 1 → TMDB 862 → IMDb tt0114709 to show the Toy Story join. A direct integer join would be unsafe even though 2,796 values overlap. Require IMDb agreement to attach metadata. Keep all 9,742 catalog titles, including the 217 with no verified metadata.

MovieLens years range from 1902 to 2018. The TMDB snapshot has 40 release dates after July 2017. Do not describe that date as a strict cutoff. See [the lineage guide](../../docs/DATA_PIPELINE.md) and [the dictionary](04_data_dictionary.csv).
