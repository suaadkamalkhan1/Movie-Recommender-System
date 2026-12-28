# Complete Data Science Presentation Script — English
**Project:** Movie Recommender System  
**Style:** Simple, clear, beginner-friendly  
**Target Time:** ~3.5–4 minutes (can tighten to **3:00** or expand up to **5:00 max**)

---

### Timing Guide
| Part | Time |
|---|---|
| Intro & What We Built | 20 sec |
| Step 1: Data Collection | 20 sec |
| Step 2: Data Understanding, Attributes & Preprocessing | 35 sec |
| Step 3: Exploratory Data Analysis (EDA) | 25 sec |
| Step 4: Feature Engineering & Selection | 25 sec |
| Step 5: Model Training (Different Models) | 40 sec |
| Step 6: Model Evaluation & Final Scores | 40 sec |
| Why We Picked the Final Models & Closing | 25 sec |
| **Total** | **~3 min 50 sec** *(tight: 3:00 · max w/ slides: 5:00)* |

---

### Intro — What We Built (20 sec)
> "Assalam-o-Alaikum everyone. Today I am presenting my **Movie Recommender System** — an end-to-end Machine Learning project built with Python, scikit-learn, FastAPI, and Streamlit. I started from an older genre-only prototype and rebuilt it using all **6 core Data Science steps**, real evaluation metrics, and an interactive web app that recommends movies based on both content and real user ratings."

---

### Step 1 — Data Collection (20 sec)
> "In **Step 1: Data Collection**, we combined real public datasets from **MovieLens (GroupLens)** and **The Movies Dataset on Kaggle (TMDB)**:
> - `movies.csv` — **9,742 movies** (1902–2018)
> - `ratings_small.csv` — **97,243 real ratings** from **671 users**
> - `movies_metadata.csv` — **45,433 metadata records**
> - `credits.csv` — **45,432 cast-and-crew records**
> - `keywords.csv` & `links_small.csv` — plot keywords and **9,525 verified ID links**."

---

### Step 2 — Data Understanding, Attributes & Cleaning (35 sec)
*(Show your Data Attributes slide / `04_data_dictionary.csv` or `Dataset Analysis → Data quality` tab.)*
> "In **Step 2: Data Cleaning and Understanding**, we first caught a major trap: MovieLens `movieId` and TMDB `id` are **different ID systems**. For example, ID 2 is *Jumanji* in MovieLens, but *Ariel* in TMDB. So we joined datasets **only** through verified `links` mappings — never directly.  
> We also removed duplicate records, parsed nested JSON safely using `ast.literal_eval()` (never `eval()`), cleaned placeholder labels like `(no genres listed)`, extracted release year and decade, and saved everything in fast **Parquet** format.  
> Our cleaned catalog has **26 attributes** — key ones are **Title, Genres, Release Year/Decade, Overview, Keywords, Top-5 Cast, Director, Runtime, Language, Vote Average, and Vote Count** — plus **4 rating attributes**: `userId`, `movieId`, `rating`, and `timestamp`."

---

### Step 3 — Exploratory Data Analysis (25 sec)
*(Show EDA charts or `Dataset Analysis` tab.)*
> "In **Step 3: EDA**, three big findings guided our models:
> 1. **Genre imbalance:** Drama and Comedy appear far more than rare genres like Film-Noir, so **TF-IDF** weighting is better than simple word counts.
> 2. **97.95% rating-matrix sparsity:** Out of every 100 possible user-movie pairs, almost 98 are empty — so we used **sparse matrices** instead of heavy dense tables.
> 3. **Long-tail cast & crew:** Most movies have modest credits while blockbusters have huge lists, so keeping the **top-5 billed cast** cuts noise."

---

### Step 4 — Feature Engineering & Selection (25 sec)
> "In **Step 4: Feature Engineering**, we turned text and lists into clean tokens — for example, collapsing names like *Tom Hanks* into `cast_tomhanks` and *John Lasseter* into `dir_johnlasseter`, with prefixes like `genre_`, `decade_`, and `dir_` so different attributes never collide. We gave **genres 2× weight** so theme stays strong.  
> And we **excluded** `movieId`, `poster_path`, `budget`, and `revenue` from similarity models — IDs are just labels, posters are only for the UI, and money spent doesn't define movie taste."

---

### Step 5 — Model Building & Training (40 sec)
> "In **Step 5: Model Training**, we avoided data leakage by sorting every user's ratings by **time (chronological split)**:
> - **68,053** ratings for **Training** (oldest 70%)
> - **14,587** for **Validation** (middle 15% — used to tune models)
> - **14,603** for **Testing** (newest 15% — locked away until the end)
>
> Then we trained **8 recommendation approaches** on the exact same split:
> 1. **Popularity Baseline** — non-personalized fallback for new users
> 2. **Bag of Words (BoW)** — word counts + cosine similarity
> 3. **TF-IDF Content** — weighted rare-word importance + cosine similarity
> 4. **LSA / TruncatedSVD Content** — compressed semantic vectors
> 5. **Item-Based Collaborative Filtering** — finds movies rated alike by users
> 6. **User-Based Collaborative Filtering** — finds users with similar taste
> 7. **SVD Matrix Factorization** — learns hidden taste factors (also predicts star ratings)
> 8. **Hybrid Model** — combines **Item-CF + rich TF-IDF** using a tuned blend (`alpha` tested on validation, **65% CF + 35% Content** won)
>
> We also compared **Sparse Cosine KNN** against **TF-IDF Cosine** for similar-movie lookup."

---

### Step 6 — Model Evaluation & Scores (40 sec)
*(Show `Model Performance → Ratings` tab or `model_comparison.png`.)*
> "In **Step 6: Model Evaluation**, we do **not** use classification accuracy — because most movies are unwatched, predicting 'not relevant' gives fake 99% accuracy. Instead, we used standard recommender metrics on **647 test users** (`rating ≥ 4.0` = relevant):
> - **Hybrid (WINNER):** `NDCG@10 = 0.0992` · `Hit Rate@10 = 43.1%` · `Precision@10 = 0.0665` · `Recall@10 = 0.0975` · `MRR@10 = 0.1807`
> - **User-Based CF:** `NDCG@10 = 0.0932` · `Hit Rate@10 = 40.2%`
> - **Item-Based CF:** `NDCG@10 = 0.0909` · `Hit Rate@10 = 38.3%`
> - **SVD Matrix Factorization:** `NDCG@10 = 0.0605` · `Hit Rate@10 = 29.4%` · Explicit star error: **`RMSE = 0.96`, `MAE = 0.73`**
> - **Popularity Baseline:** `NDCG@10 = 0.0549` · `Hit Rate@10 = 25.2%`
> - **Content-only (TF-IDF / BoW / LSA):** `NDCG@10 = 0.0136 / 0.0103 / 0.0068`
>
> For **similar-movie lookup**, **TF-IDF Weighted Content** achieved **Series Proxy MRR@10 = 0.9049**, **NDCG@10 = 0.7947**, and **92.5% top-10 overlap** with Sparse Cosine KNN — in just **0.925 ms** (over 2× faster than KNN's `2.19 ms`)."

---

### Why We Picked These Final Models & Closing (25 sec)
> "So why did we pick our two final models?
> - For **Personalized Recommendations**, we picked the **Hybrid model (65% Item-CF + 35% Rich TF-IDF)** because it got the **highest validation and test scores across every ranking metric** — beating standalone CF, SVD, Popularity, and Content models — while handling new/cold-start movies through content features and running in just **1.35 ms/query**.
> - For **Similar-Movie Lookup**, we picked **TF-IDF + Cosine (Weighted Content)** because it is accurate, explainable term-by-term, light on RAM, and under **1 millisecond** per query.
>
> Everything is reproducible, tested, and served live through our FastAPI backend and 7-tab Streamlit web app. Thank you — I'm ready for your questions!"
