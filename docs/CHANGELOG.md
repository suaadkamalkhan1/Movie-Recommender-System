# Changelog

## Continuation · 24 December 2026

- Added verified Kaggle enrichment, a chronological user benchmark, full-candidate hybrid ranking, append-only tracking batches and validation-driven deployment.
- Separated series, credits and preference tasks. Repaired artifact paths, filtered personalization and navigation.
- Added movie details, ratings discovery, posters, live data analysis and run inspection. Refreshed ten notebooks, tests, screenshots and presentation materials.

## Inherited v2 change log · 24 December 2026

The earlier change log describes work at handover. Some claims about ratings support and model evaluation were premature. See the [handover audit](HANDOVER_AUDIT.md) for verification.

- **Added:** Full modular architecture (`src/data`, `src/features`, `src/models`, `src/evaluation`, `src/recommendation`, `src/utils`), `config/config.yaml`, `pyproject.toml`, `.env.example`.
- **Added:** Safe `ast.literal_eval()` parsing and validation for TMDB `credits.csv` (45,476 → 45,432 unique records, 181 MB → 7.3 MB Parquet).
- **Added:** Explicit ID-space collision guard blocking unsafe joins between MovieLens `movieId` and TMDB `id`.
- **Fixed:** Original `main.py` duplicate-title crash, self-recommendation tie bug, descending-vs-purity genre sorting contradiction, `(no genres listed)` pollution, XSS HTML interpolation, and ~724 MB dense $N \times N$ similarity matrix.
- **Added:** Catalog Baseline, Sparse BoW, Tuned Sparse TF-IDF, Sparse Cosine KNN, Dense LSA/SVD, TMDB Credits Recommender, plus unit-tested Collaborative Filtering (Item-CF, User-CF, SVD CF) & Hybrid (Weighted/RRF) ready for `ratings_small.csv`.
- **Added:** FastAPI REST backend (`app/backend/main.py`) with Pydantic schemas and 10 endpoints.
- **Rebuilt:** 6-page dark cinematic Streamlit UI (`app.py` + `app/frontend/`) with live Model Performance Dashboard backed by real experiment JSON/CSV outputs.
- **Added:** 10 executed Jupyter notebooks (`notebooks/`), 16+ high-res figures & architecture diagrams (`reports/figures/`), 12-test pytest suite, full `docs/`, and complete `reports/presentation_assets/` kit including 50+ viva Q&As and a 20-slide presentation outline & script.
- **Fixed:** Added `credits.csv` and large generated files to `.gitignore` to protect GitHub pushes.

## v1.0.0 — Original Prototype (Prior)
- Single-script genre-only cosine similarity recommender (`main.py`) + single-page Streamlit UI (`app.py`) on `movies.csv` (9,742 rows).
