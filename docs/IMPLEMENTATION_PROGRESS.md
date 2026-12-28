# Implementation progress · 24 December 2026

- [x] Inspected the original four commits and uncommitted v2 work. Audited documentation, saved outputs, data, app and models. See [handover audit](HANDOVER_AUDIT.md).
- [x] Verified the inherited 12 tests, six Streamlit views, both live servers and all ten fitted indexes.
- [x] Integrate and verify additional data. Preserve existing catalog and credits tracks.
- [x] Run independent model selection, test evaluation and tracking.
- [x] Connect deployment artifacts, UI, analytics and API.
- [x] Regenerate academic materials, execute notebooks and verify end to end.

## Data verification

Fetched five public Kaggle files, verified six Kaggle hashes including local credits and validated seven raw schemas. Credits parsing and catalog integration succeeded in 45.26 seconds with 1,171,060 KiB peak RSS. Preserved 9,742 MovieLens rows, linked 9,525 and retained 97,243 ratings across 671 users. The full 26M rating archive was unnecessary for this CPU study.

## Experiment verification

61 new records saved in the batch referenced by model_metrics.json. Train, validation and test have 68,053, 14,587 and 14,603 events. Hybrid beat single models on validation NDCG@10 (0.117110), then reached 0.099155 on 647 eligible test users. The separate series holdout has 16 series and 82 queries. Saved and reloaded the hybrid, metadata and item indexes. Training and evaluation took 80.15 seconds with 596,048 KiB peak RSS.

## Integration checks

All seven Streamlit pages and the search → movie → favorite flow ran in AppTest. Real Chrome loaded poster cards and both dashboards. The first fresh notebook run identified missing credits null counts. After correcting validation, all ten notebooks ran, with 51 executed code cells and visible output. Initial extended suite returned 24 passes and one failure for a read-only genre mask on pandas 3. The service now copies that mask before excluding prior movies.

After copying the genre mask, all 25 tests passed in 13.39 seconds. Browser checks at 1400 × 1150 and 390 × 844 confirmed visible poster cards after collapsing the filters. The presentation folder includes four Chrome captures, a 20-slide HTML deck, outline, notes and 55 viva questions.

## Final verification

- Added TMDB title search alongside numeric lookup. The final suite passed all 25 tests in 13.26 seconds with no skips. The loopback smoke test started both servers and verified discovery, details, recommendations, credits and personalized explanations. It shut down both servers afterward.
- Rebuilt from the seven raw inputs in a separate temporary project directory. The first training process was interrupted. Rerunning the experiment command against the newly processed data completed successfully. All six processed tables matched exactly. Across the seven comparison and tuning CSVs, only fit time, mean latency and p95 latency varied.
- Validated notebook structure, execution counts and visible output for all ten notebooks. The 51 code cells contained no saved errors. Checked local Markdown links. Chrome rendered all 20 slides at 1440 × 810 with all figures loaded. The [standalone PDF](../reports/presentation_assets/CineMatch.pdf) has 20 pages.
- The [experiment table](../reports/presentation_assets/10_training_experiments/experiment_runs.csv) contains all 61 runs for the reported batch. Use Model Performance → Experiments to inspect runs interactively. The [project report](PROJECT_REPORT.md) and [evaluation protocol](EVALUATION_METHODOLOGY.md) document the scope of the claims.
