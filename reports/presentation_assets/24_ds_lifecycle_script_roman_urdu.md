# Complete Data Science Presentation Script — Roman Urdu
**Project:** Movie Recommender System  
**Style:** Bilkul simple, aasan aur natural  
**Target Time:** ~3.5–4 minutes (tezi se **3:00** | detail ke saath **5:00 max**)

---

### Timing Guide
| Part | Time |
|---|---|
| Intro & Humne Kya Banaya | 20 sec |
| Step 1: Data Collection | 20 sec |
| Step 2: Data Understanding, Attributes & Cleaning | 35 sec |
| Step 3: Exploratory Data Analysis (EDA) | 25 sec |
| Step 4: Feature Engineering & Selection | 25 sec |
| Step 5: Model Building & Training | 40 sec |
| Step 6: Model Evaluation & Scores | 40 sec |
| Final Model Kyun Pick Kiya & Closing | 25 sec |
| **Total** | **~3 min 50 sec** *(tight: 3:00 · max: 5:00)* |

---

### Intro — Humne Kya Banaya (20 sec)
> "Assalam-o-Alaikum everyone. Aaj main apna **Movie Recommender System** present kar raha hoon — ek complete Machine Learning project jo Python, scikit-learn, FastAPI aur Streamlit se banaya gaya hai. Pehle mera ek basic genre-only prototype tha; usko upgrade karke humne poore **6 Data Science steps**, real evaluation metrics, aur ek modern web app banayi hai jo content aur user ratings dono ki base par movies recommend karti hai."

---

### Step 1 — Data Collection (20 sec)
> "**Step 1: Data Collection** mein humne **MovieLens (GroupLens)** aur **Kaggle ki The Movies Dataset (TMDB)** se real datasets collect kiye:
> - `movies.csv` — **9,742 movies** (1902 se 2018)
> - `ratings_small.csv` — **671 users ki 97,243 real ratings**
> - `movies_metadata.csv` — **45,433 metadata records**
> - `credits.csv` — **45,432 cast aur crew records**
> - `keywords.csv` aur `links_small.csv` — keywords aur **9,525 verified ID links**."

---

### Step 2 — Data Understanding, Attributes & Cleaning (35 sec)
*(Data Attributes slide / `04_data_dictionary.csv` ya `Dataset Analysis → Data quality` dikhayein.)*
> "**Step 2: Data Cleaning & Understanding** mein hamein ek bohat important problem mili: MovieLens `movieId` aur TMDB `id` **different ID systems** hain. Misal ke taur par ID 2 MovieLens mein *Jumanji* hai, lekin TMDB mein *Ariel*. Isliye humne datasets ko **sirf verified `links` file** ke zariye join kiya, directly kabhi nahi.  
> Phir humne duplicate rows hatayi, JSON data ko safely `ast.literal_eval()` se parse kiya (`eval()` bilkul use nahi kiya), `(no genres listed)` clean kiya, release year aur decade nikale, aur data ko fast **Parquet** format mein save kiya.  
> Clean catalog mein **26 attributes** hain — main attributes: **Title, Genres, Release Year/Decade, Overview, Keywords, Top-5 Cast, Director, Runtime, Language, Vote Average, aur Vote Count** — aur ratings table mein **4 attributes**: `userId`, `movieId`, `rating`, aur `timestamp`."

---

### Step 3 — Exploratory Data Analysis / EDA (25 sec)
*(EDA charts ya `Dataset Analysis` tab dikhayein.)*
> "**Step 3: EDA** se 3 main cheezein samne aayin:
> 1. **Genre imbalance:** Drama aur Comedy bohat zyada hain, rare genres kam — isliye **TF-IDF** simple counts se behtar hai.
> 2. **97.95% rating-matrix sparsity:** User-movie table ke taqreeban 98% cells khali hain — isliye humne **sparse matrices** use kiye.
> 3. **Long-tail cast & crew:** Kuch movies mein 100+ log hote hain, isliye noise kam karne ke liye humne sirf **top-5 billed actors** rakhe."

---

### Step 4 — Feature Engineering & Selection (25 sec)
> "**Step 4: Feature Engineering** mein humne raw text aur lists ko clean tokens mein badla — jaise *Tom Hanks* ko `cast_tomhanks` aur *John Lasseter* ko `dir_johnlasseter` banaya, aur prefixes (`genre_`, `decade_`, `dir_`) lagaye taake alag attributes aapas mein mix na hon. **Genres ko 2× weight** diya taake movie ka theme strong rahe.  
> Aur **`movieId`, `poster_path`, `budget`, `revenue`** ko similarity model se **bahar rakha** — IDs sirf labels hain, poster sirf UI ke liye hai, aur paisa movie ke taste ko define nahi karta."

---

### Step 5 — Model Building & Training (40 sec)
> "**Step 5: Model Training** mein future data leakage rokne ke liye humne har user ki ratings ko **time ke hisaab se (chronological split)** divide kiya:
> - **68,053** ratings — **Training** (sab se purani 70%)
> - **14,587** ratings — **Validation** (beech ki 15% — model tuning ke liye)
> - **14,603** ratings — **Testing** (sab se nayi 15% — bilkul end mein check karne ke liye)
>
> Is same split par humne **8 different models** train kiye:
> 1. **Popularity Baseline** — new users ke liye fallback
> 2. **Bag of Words (BoW)** — word counts + cosine similarity
> 3. **TF-IDF Content** — rare/important words ko zyada weight + cosine similarity
> 4. **LSA / TruncatedSVD Content** — compressed semantic vectors
> 5. **Item-Based Collaborative Filtering (Item-CF)** — jin movies ko users ne ek jaisa rate kiya
> 6. **User-Based Collaborative Filtering (User-CF)** — ek jaise taste wale users
> 7. **SVD Matrix Factorization** — hidden taste patterns (star rating prediction bhi karta hai)
> 8. **Hybrid Model** — **Item-CF + rich TF-IDF** ka combination (validation par tune karke **65% CF + 35% Content** best nikla)
>
> Is ke saath similar movies ke liye **Sparse Cosine KNN** ka comparison bhi TF-IDF Cosine se kiya."

---

### Step 6 — Model Evaluation & Scores (40 sec)
*(Show `Model Performance → Ratings` tab ya `model_comparison.png`.)*
> "**Step 6: Model Evaluation** mein humne **classification accuracy** use **nahi** ki, kyunke zyada tar movies unwatched hoti hain to fake 99% accuracy aa jati hai. Iske bajaye humne **647 held-out test users** (`rating ≥ 4.0` = relevant) par popular recommender scores measure kiye:
> - **Hybrid (WINNER):** `NDCG@10 = 0.0992` · `Hit Rate@10 = 43.1%` · `Precision@10 = 0.0665` · `Recall@10 = 0.0975` · `MRR@10 = 0.1807`
> - **User-Based CF:** `NDCG@10 = 0.0932` · `Hit Rate@10 = 40.2%`
> - **Item-Based CF:** `NDCG@10 = 0.0909` · `Hit Rate@10 = 38.3%`
> - **SVD Matrix Factorization:** `NDCG@10 = 0.0605` · `Hit Rate@10 = 29.4%` · Rating error: **`RMSE = 0.96`, `MAE = 0.73`**
> - **Popularity Baseline:** `NDCG@10 = 0.0549` · `Hit Rate@10 = 25.2%`
> - **Content-only (TF-IDF / BoW / LSA):** `NDCG@10 = 0.0136 / 0.0103 / 0.0068`
>
> Aur **similar-movie lookup** mein **TF-IDF Weighted Content** ko **MRR@10 = 0.9049**, **NDCG@10 = 0.7947**, aur Sparse Cosine KNN ke saath **92.5% overlap** mila — sirf **0.925 ms** per query mein (KNN ke `2.19 ms` se 2× se zyada fast)."

---

### Final Models Kyun Pick Kiye & Closing (25 sec)
> "To humne yeh do final models kyun pick kiye?
> - **Personalized Recommendations** ke liye **Hybrid model (65% Item-CF + 35% Rich TF-IDF)** pick kiya, kyunke isne **validation aur test dono par har ranking metric mein sab se behtar score diya**, naye (cold-start) movies ko content se handle karta hai, aur ek query **1.35 ms** mein solve karta hai.
> - **Similar Movies** ke liye **TF-IDF + Cosine (Weighted Content)** pick kiya, kyunke yeh fast (< 1 ms), memory-light, accurate aur har recommendation ki clear explanation deta hai.
>
> Poora system reproducible hai, automated tests se verified hai, aur FastAPI + Streamlit app ke through live chal raha hai. Shukriya — agar koi sawal ho to zaroor poochein!"
