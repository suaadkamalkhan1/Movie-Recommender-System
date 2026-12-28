# Live Demo Script — English (2.5–3 Min Average | 5 Min Max)

**Project:** Movie Recommender System  
**Target Pace:** ~2.5–3 minutes (smooth, natural demo) | Expand Q&A points up to 5 minutes max  
**Tip:** Open `streamlit run app.py` before presenting so the models are already cached in memory.

---

### Quick Timing Guide
| Section | Target Time |
|---|---|
| Opening | 15 sec |
| Tab 1: Home & Discovery | 25 sec |
| Tab 2: Movie Details | 20 sec |
| Tab 3: Recommendations | 30 sec |
| Tab 4: Personalized Picks | 30 sec |
| Tab 5: Model Performance | 35 sec |
| Tab 6: Dataset Analysis | 20 sec |
| Tab 7: Project Info & Closing | 15 sec |
| **Total** | **~3 min 10 sec** (tight run: **2:30** · with questions/extras: **5:00 max**) |

---

### Opening (~15 sec)
> "Assalam-o-Alaikum / Good morning everyone. This is my **Movie Recommender System** — a complete, end-to-end Machine Learning application built with Python, scikit-learn, FastAPI, and Streamlit. It combines **9,742 MovieLens films** (1902–2018), **97,243 real user ratings from 671 users**, **9,525 verified links**, and **45,432 TMDB cast-and-crew records**. Let me walk you through each tab live."

---

### Tab 1 — Home & Discovery (~25 sec)
*(Action: Show landing screen, type `Matrix` or `Toy Story` in search, clear it, briefly open the Filter expander and switch Sort By to `Top rated` or `Popular`.)*
> "Starting on **Home & Discovery**, users can search any film instantly or browse by **Genre, Decade, and Rating**. Notice the real rating averages and counts on each card — these are computed strictly from the training/fitting partition to avoid test leakage. When I search *Toy Story*, matching titles appear immediately, and clicking **Details & similar films** jumps straight into that movie."

---

### Tab 2 — Movie Details (~20 sec)
*(Action: Click `Details & similar films` on a movie like `Toy Story (1995)` or `The Matrix (1999)`.)*
> "Here in **Movie Details**, we see verified metadata pulled through proper ID linking — MovieLens ID, release year, genres, synopsis, runtime, director, top cast, and keywords. Users can click **Add to my favorites** to save it as a 5-star pick, and right below are 6 similar movies with expandable **Why this movie?** explanations."

---

### Tab 3 — Recommendations (~30 sec)
*(Action: Go to **Recommendations**, pick a seed movie like `The Matrix`, expand one `Why this movie?` box, then quickly switch to the second sub-tab `TMDB · 45,432 credits records` and click `Find Similar by Cast & Crew` on ID `862`.)*
> "In the **Recommendations** tab, users can switch between multiple retrieval models — **TF-IDF Weighted Content** is our selected similar-movie model because it balances franchise relevance, genre consistency, and sub-millisecond speed (`0.925 ms`). Every card has a clear explanation showing shared genres, era, and terms — and we explicitly note that **cosine similarity is vector closeness, not accuracy**.  
> In the second sub-tab, we search across **45,432 TMDB credit records** separately to find movies sharing the same **cast, directors, and crew**."

---

### Tab 4 — Personalized Picks (~30 sec)
*(Action: Go to **Personalized Picks**, quickly search and add 2 movies — e.g. `Inception` at 5.0 and `The Matrix` at 4.5 — show the results update.)*
> "Next is **Personalized Picks**. When a user has no selections yet, the system handles the **cold-start problem** gracefully. Once I rate a couple of movies above 3 stars, it generates live recommendations using our validation-winning **Hybrid model** — combining **65% Item-Based Collaborative Filtering** with **35% rich TF-IDF content features**. Notice every movie I rated is automatically excluded from the results."

---

### Tab 5 — Model Performance (~35 sec)
*(Action: Open **Model Performance**. Pause on the KPI strip and `Ratings` bar chart, then click briefly across `Experiments`, `Series proxy`, and `Preprocessing`.)*
> "This **Model Performance** dashboard is completely driven by real saved experiment files — zero hardcoded numbers. On a **chronological per-user split** across **647 held-out test users** (`rating ≥ 4.0`), our **Hybrid model** beat every single standalone model with **Test NDCG@10 = 0.0992** and **Hit Rate@10 = 43.1%**, ahead of User-CF (`0.0932`), Item-CF (`0.0909`), SVD (`0.0605`), and Popularity (`0.0549`). SVD explicit star prediction achieves **RMSE = 0.96** and **MAE = 0.73**.  
> Under **Experiments**, every logged run is inspectable; **Series proxy** verifies our TF-IDF model gets **0.905 MRR@10** and **92.5% overlap** with Sparse Cosine KNN at over twice the speed; **Credits** proves cast-only similarity recovers the same director **31%** of the time with zero director leakage; and **Preprocessing** audits every cleaning step."

---

### Tab 6 — Dataset Analysis (~20 sec)
*(Action: Open **Dataset Analysis**, quickly click `Catalog`, `Ratings`, and `Cast & directors`.)*
> "In **Dataset Analysis**, we visualize the real data behind our decisions: genre imbalance (Drama & Comedy dominate, motivating TF-IDF), release trends from 1902 to 2018, the sparse user-item rating matrix showing why sparse structures are essential, and the most frequent actors and directors from the TMDB credits dataset."

---

### Tab 7 — Project Info & Closing (~15 sec)
*(Action: Open **Project Info**, scroll briefly to show the system architecture diagram.)*
> "Finally, **Project Info** documents the system architecture, data sources, verified ID-mapping rule, and historical snapshot limitations. That completes the live demo of the **Movie Recommender System** — thank you, and I am happy to answer any questions!"

---

### Optional 1–2 Min Expansion (If Instructor Allows Full 5 Min)
- Expand **Model Performance → Tuning** to show why `alpha=0.65` and unigrams `(1,1)` won on validation.
- Mention the **ID-space collision catch** (`MovieLens ID 2 = Jumanji` vs `TMDB ID 2 = Ariel`), fixed by using verified `links` mapping.
- Show **FastAPI Swagger UI** (`/docs`) briefly if open in another tab.
