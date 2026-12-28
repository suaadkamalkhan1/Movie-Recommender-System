# Limitations and follow-up experiments

- The history is static. MovieLens and TMDB snapshots differ, with 217 unenriched MovieLens titles and 2,761 ratings excluded. The full ratings archive was outside the CPU experiment.
- Ranking uses fitted titles and evaluable users. It excludes 684 cold test interactions. A separate cold-item study should evaluate content fallback.
- Chronology is local to each user. Repeat across global cutoffs to measure catalog drift. Observational logs cannot prove viewer satisfaction.
- English titles dominate and ASCII normalization strips some names. Test multilingual normalization and a small pretrained encoder against the present LSA baseline.
- The chosen hybrid covers fewer distinct titles than pure TF-IDF. Compare diversity-aware reranking at fixed NDCG and repeat across samples.
- Title words favor the series proxy. Full credits indexes include directors. The cast-only score is the relevant cross-field check.
- Artifacts are local and version-sensitive. Remote posters may expire. No public deployment or online trial is included.
