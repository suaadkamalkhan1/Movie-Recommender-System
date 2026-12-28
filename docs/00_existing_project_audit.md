# 00 — Original prototype audit

This document records the state before the first upgrade. See the [handover audit](HANDOVER_AUDIT.md) for the later review and [implementation progress](IMPLEMENTATION_PROGRESS.md) for the verified outcome.

**Audit Date:** 2026-12-24  
**Repository:** `/home/m-s-q/Documents/Project/Movie-Recommender-System`  
**Git Branch / HEAD:** `main` @ `3a65c85` (`Added Dev Container Folder`)

---

## 1. Executive Summary

The existing repository (**CineMatch**) is a single-purpose, genre-only movie recommender built with **Streamlit**, **pandas**, and **scikit-learn**. While the existing Streamlit UI demonstrates strong visual polish (dark theme, IMDb gold accents, glassmorphism cards), the underlying Machine Learning pipeline is minimal, unvalidated, memory-inefficient, and contains several correctness bugs.

Crucially, the newly added `credits.csv` (from Kaggle's *The Movies Dataset*, 45,476 rows, TMDB IDs) **cannot be joined directly** to the existing `movies.csv` (from *MovieLens*, 9,742 rows, MovieLens `movieId`s), because the two files use **completely different ID spaces**. Several essential companion CSVs from *The Movies Dataset* are currently missing from the repository.

---

## 2. Repository Inventory (Pre-Upgrade)

| File | Size | Tracked in Git | Role |
|---|---|---|---|
| `app.py` | 39.8 KB (913 lines) | Yes | Monolithic Streamlit frontend + inline CSS + HTML rendering |
| `main.py` | 1.5 KB (53 lines) | Yes | Genre-based cosine similarity engine (executes on import) |
| `movies.csv` | 494.4 KB (9,742 rows) | Yes | MovieLens movie catalog (`movieId`, `title`, `genres`) |
| `credits.csv` | 189.9 MB (45,476 rows) | **Untracked** | Newly added Kaggle/TMDB credits (`cast`, `crew`, `id`) |
| `requirements.txt` | 52 B | Yes | `streamlit>=1.28.0`, `pandas>=2.0.0`, `scikit-learn>=1.3.0` |
| `README.md` | 5.9 KB | Yes | Project documentation |
| `.gitignore` | 41 B | Yes | Ignores `__pycache__/`, `*.pyc`, `.venv/`, `my_venv/`, `*.env` |
| `.devcontainer/devcontainer.json` | 1.1 KB | Yes | GitHub Codespaces / VS Code Dev Container config (Python 3.11) |

**Git History:**
- `3a65c85` — Added Dev Container Folder
- `72a73ee` — Redesign: CineMatch — cinematic dark-theme movie recommender UI
- `95cdc49` — Update repository URL in README
- `1358c46` — Initial commit: Genre-based movie recommendation system

---

## 3. Existing Architecture & Recommendation Approach

```
movies.csv (9,742 MovieLens rows)
        │
        ▼
   main.py (executed at Python import time)
     • splits pipe-separated genres
     • MultiLabelBinarizer -> dense binary genre matrix (9,742 × 20)
     • cosine_similarity -> FULL DENSE matrix (9,742 × 9,742, float64 ≈ 724 MB RAM!)
     • indices = pd.Series(movies.index, index=movies["title"])
        │
        ▼
   app.py (Streamlit monolithic UI)
     • imports main.py globals directly
     • sidebar: genre selectbox, top-N slider (3–20), "Find Movies" button
     • search bar: substring title filter + expander calling recommend_movies()
     • 3-column card grid with CSS gradient posters & genre chips
     • synthetic "match score" formula computed inline in app.py
```

**Algorithms currently implemented:**
1. **`recommend_movies(title, top_n=5)`**: Multi-hot genre encoding via `MultiLabelBinarizer` + pairwise `cosine_similarity` lookup.
2. **`recommend_by_genre(genre, top_n=5)`**: Filters movies containing the selected genre and sorts by `genre_count` **descending**.

**Frameworks & Libraries:**
- Python (Dev Container specifies 3.11; host system default `/usr/bin/python3` is 3.14.4 with no project venv yet; `uv`, `python3.11`, `node`, `npm`, and `jupyter-notebook` are installed in `~/.local/bin`)
- `streamlit>=1.28.0`
- `pandas>=2.0.0`
- `scikit-learn>=1.3.0`

---

## 4. Actual Dataset Inspection

### 4.1 `movies.csv` (Present — MovieLens format)
- **Rows:** 9,742 | **Columns:** 3 (`movieId`, `title`, `genres`)
- **Null values:** 0 (however, 34 rows contain the placeholder string `(no genres listed)`)
- **Unique `movieId`s:** 9,742 | **Unique `title`s:** 9,737 (**5 duplicate titles**)
  - `Emma (1996)` (`838`, `26958`)
  - `Saturn 3 (1980)` (`2851`, `168358`)
  - `Confessions of a Dangerous Mind (2002)` (`6003`, `144606`)
  - `Eros (2004)` (`32600`, `147002`)
  - `War of the Worlds (2005)` (`34048`, `64997`)
- **Genre tokens:** 20 total (19 real genres + `(no genres listed)`)
  - Top: Drama (4,361), Comedy (3,756), Thriller (1,894), Action (1,828), Romance (1,596)
  - Rare: Film-Noir (87), IMAX (158), Western (167), `(no genres listed)` (34)
- **Release year range (extracted from title):** 1902–2018 (13 titles missing a `(YYYY)` pattern)

### 4.2 `credits.csv` (Present — Kaggle *The Movies Dataset* / TMDB format)
- **Rows:** 45,476 | **Columns:** 3 (`cast`, `crew`, `id`)
- **Invalid non-integer `id`s:** 0
- **Unique TMDB `id`s:** 45,432 (**43 duplicate ID keys, 44 extra rows**)
  - 36 duplicate IDs have identical `cast` & `crew`
  - 7 duplicate IDs have **conflicting** `cast`/`crew` payloads
- **Empty `cast` (`[]`):** 2,418 rows (5.3%)
- **Empty `crew` (`[]`):** 771 rows (1.7%)
- **Sample verification:** TMDB `id=862` is *Toy Story* (`Tom Hanks`, `Tim Allen`, `Don Rickles`, Director: `John Lasseter`).

### 4.3 Critical ID Mismatch Verification
Direct integer overlap between `movies.csv.movieId` and `credits.csv.id` is **2,796 IDs** — **100% coincidental collisions across different movies**:

| Shared Integer ID | `movies.csv` (MovieLens `movieId`) | `credits.csv` (TMDB `id`) — Actual Movie |
|---|---|---|
| `2` | *Jumanji (1995)* | *Ariel* (Turo Pajala, dir. Aki Kaurismäki) |
| `3` | *Grumpier Old Men (1995)* | *Shadows in Paradise* (Matti Pellonpää, dir. Aki Kaurismäki) |
| `5` | *Father of the Bride Part II (1995)* | *Four Rooms* (Tim Roth, Antonio Banderas, dir. Tarantino et al.) |
| `11` | *American President, The (1995)* | *Star Wars* (Mark Hamill, Harrison Ford, dir. George Lucas) |
| `13` | *Balto (1995)* | *Forrest Gump* (Tom Hanks, Robin Wright, dir. Robert Zemeckis) |
| `18` | *Four Rooms (1995)* | *The Fifth Element* (Bruce Willis, Gary Oldman, dir. Luc Besson) |

**Conclusion:** Joining `movies.csv` and `credits.csv` directly without `links.csv` / `links_small.csv` would corrupt the dataset.

### 4.4 Missing Files from Kaggle's *The Movies Dataset*
| File | Status | Purpose in Upgraded System |
|---|---|---|
| `movies_metadata.csv` | **Missing** | Core ~45k movie catalog (title, overview, genres, release_date, runtime, budget, revenue, popularity, vote_average, vote_count, original_language, production_companies, production_countries, poster_path, TMDB `id`) |
| `keywords.csv` | **Missing** | Plot keywords per TMDB `id` for richer content-based NLP features |
| `links.csv` / `links_small.csv` | **Missing** | Verified mapping between MovieLens `movieId`, IMDb `imdbId`, and TMDB `tmdbId` |
| `ratings_small.csv` / `ratings.csv` | **Missing** | Historical user ratings (`userId`, `movieId`, `rating`, `timestamp`) required for collaborative filtering, hybrid modeling, and offline ranking/rating evaluation |

---

## 5. Identified Limitations, Bugs & Risks

### Critical Bugs in Original Code
1. **Duplicate-title crash (`main.py:24-28`)**: `indices = pd.Series(movies.index, index=movies["title"])` returns a `pd.Series` instead of a scalar for the 5 duplicate titles, causing `recommend_movies()` to fail with `ValueError` on ambiguous truth values.
2. **Self-recommendation / wrong-skip bug (`main.py:34`)**: `sim_scores[1:top_n + 1]` assumes the query movie always lands at index 0. With identical genre vectors (score = 1.0), another movie frequently lands at index 0 and the query movie can be returned in its own recommendations.
3. **Logic contradiction between backend and UI (`main.py:45-47` vs `app.py:613-623` & `README.md`)**: `main.py` sorts `recommend_by_genre` by `genre_count` **descending** (most genres first), whereas `app.py` and `README.md` calculate and describe a "genre purity" score rewarding **fewer** genres.
4. **Placeholder genre pollution (`main.py:11`)**: `(no genres listed)` (34 movies) is treated as a real genre and exposed in the UI dropdown.
5. **Unescaped HTML interpolation (`app.py:694, 709, 730, 822`)**: User `search_query` and movie titles are inserted directly into `unsafe_allow_html=True` strings without `html.escape()`.

### Performance & Scalability Problems
6. **Dense $N \times N$ similarity matrix (`main.py:21`)**: At import time, `cosine_similarity(genre_matrix, genre_matrix)` allocates a `9,742 × 9,742` float64 matrix (~**724 MB** RAM). Scaling to ~45,400 movies would require **~16.5 GB RAM** and crash student hardware (this machine has **6.7 GiB total RAM**).
7. **Work executed at import time**: Importing `main.py` always loads CSVs and recomputes the full similarity matrix; no saved artifacts exist.
8. **Artificial sleep delay (`app.py:766`)**: Loops `time.sleep(0.04)` 6 times (~240 ms fake delay) on every genre query.
9. **O(n²) rank lookup (`app.py:800`)**: `list(recs_df.index).index(movie_row.name)` runs linearly inside the card loop.

### Data Science, MLOps & Engineering Gaps
10. **No rich content features**: Only binary genres were used — no overview, keywords, cast, director, year, language, or popularity signals.
11. **No collaborative filtering, personalization, or hybrid model**: No user-item interaction modeling or cold-start strategy.
12. **No offline evaluation or metrics**: No train/val/test split, no ranking metrics (Precision@K, Recall@K, NDCG@K, Hit Rate, MRR), no coverage/diversity/latency measurements, and no baseline comparisons.
13. **No experiment tracking or reproducibility**: No config files, fixed seeds, artifact versioning, or MLflow/JSON tracking.
14. **Hardcoded paths & missing packaging**: `pd.read_csv("movies.csv")` breaks if invoked from another working directory; no `pyproject.toml`.
15. **Untracked 182 MB CSV**: `credits.csv` is not in `.gitignore` and exceeds GitHub's 100 MB single-file limit.
16. **Zero automated tests, zero notebooks, zero academic documentation or presentation assets.**
17. **Outdated/incomplete dependencies & unused code**: `app.py` imports unused `random` and `cosine_sim`.

---

## 6. Reusable Components vs. Replacements

| Existing Component | Decision | Rationale |
|---|---|---|
| Dark cinematic theme palette (`#0a0a0f`, `#12121a`, `#f5c518`, `#e50914`), typography & glass card aesthetics | **Preserve & Elevate** | Strong visual identity; refactor into clean multi-page UI (with safe HTML escaping) |
| `movies.csv` (9,742 real MovieLens movies) | **Preserve in `data/raw/`** | Valid real dataset; primary catalog if full Kaggle metadata is unavailable, or joinable via `links.csv` |
| `credits.csv` (45,476 real TMDB credit records) | **Preserve in `data/raw/` (gitignored)** | Valid real dataset; parsed with `ast.literal_eval` safely; joins cleanly to `movies_metadata.csv` once added |
| `.devcontainer/devcontainer.json` | **Update** | Keep Python 3.11 support, update install/run commands |
| `main.py` | **Replace with modular `src/` package** (keep thin compatibility wrapper if needed) | Fixes all bugs, eliminates dense $N \times N$ matrix, adds sparse/KNN/TF-IDF/BoW/SVD/Hybrid engines |
| `app.py` | **Rebuild into modular multi-page app** (keeping Streamlit OR FastAPI+React) | Preserves UX polish while adding Movie Details, Recommendations, Personalized, Model Performance Dashboard, and Project Info |
| `requirements.txt` | **Upgrade + add `pyproject.toml`** | Add full ML, evaluation, plotting, notebook, testing, and tracking dependencies |
| `README.md` | **Rewrite** | Reflect real upgraded architecture, verified metrics, reproduction commands, and attributions |

---

## 7. Proposed Upgraded Architecture & Roadmap

- **Phase 1 (Complete):** Repository audit, dataset & ID-mismatch verification, hardware check (`6.7 GiB RAM`, 12 cores, `uv` + `python3.11` + `node`).
- **Phase 2:** Directory scaffolding, `pyproject.toml`, `.gitignore`, `.env.example`, Python 3.11 virtual environment, dataset validation module supporting both **Full Kaggle Mode** (when `movies_metadata.csv` + companion CSVs are present) and **Available-Data Mode** (`movies.csv` + `credits.csv` analyzed separately without invalid joins).
- **Phase 3:** Data understanding, EDA, high-resolution figures, data dictionary, and preprocessing pipeline (`src/data/`, notebooks 01–03).
- **Phase 4:** Feature engineering & feature selection comparisons (`src/features/`, notebook 04).
- **Phase 5:** Baseline & content-based models (Popularity, BoW + Cosine, TF-IDF + Cosine, Sparse KNN, optional Semantic Embeddings) (`src/models/`, notebooks 05–06).
- **Phase 6:** Collaborative filtering (Item-based, User-based, Truncated SVD matrix factorization) when ratings & links are present (notebook 07).
- **Phase 7:** Hybrid recommendation & hyperparameter tuning (notebook 08).
- **Phase 8:** Scientific evaluation, metric computation, model comparison charts, and best model selection (`src/evaluation/`, notebooks 09–10).
- **Phase 9–10:** Backend service + redesigned cinematic frontend with real dashboard metrics.
- **Phase 11:** Automated pytest suite, smoke tests, latency/memory profiling.
- **Phase 12:** Executed notebooks, complete documentation (`docs/`), and full `reports/presentation_assets/` folder including viva Q&A (50+ questions) and 15–20 slide presentation outline & script.
