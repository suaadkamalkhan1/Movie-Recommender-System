# Cleaning sequence

Use cleaning_summary.csv to trace affected and remaining counts. Preserve the earliest valid rating per user and movie, convert stars to float32 and timestamps to integer seconds, and keep simultaneous ratings together. The 2,761 excluded events refer to titles outside movies.csv.

Preserve distinct movie IDs even when names coincide. Parse nested credits with literal and JSON parsers. Keep the longest payload per duplicate ID as a completeness heuristic. Convert unknown financial zeros to missing values for EDA. Join credits and keywords on TMDB IDs, then attach metadata to MovieLens using the bridge plus IMDb agreement.

The manifest contains complete source hashes. A count of zero missing ratings is different from an empty user–item position.
