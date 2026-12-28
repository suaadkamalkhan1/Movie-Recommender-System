# Live Demo Script — Roman Urdu (2.5–3 Min Average | 5 Min Max)

**Project:** Movie Recommender System  
**Target Pace:** ~2.5–3 minutes (smooth, natural demo) | Sawal-jawab ke saath max 5 minutes  
**Tip:** Presentation se pehle `streamlit run app.py` chala kar app open rakhein taake models pehle se load hon.

---

### Quick Timing Guide
| Section | Time |
|---|---|
| Opening | 15 sec |
| Tab 1: Home & Discovery | 25 sec |
| Tab 2: Movie Details | 20 sec |
| Tab 3: Recommendations | 30 sec |
| Tab 4: Personalized Picks | 30 sec |
| Tab 5: Model Performance | 35 sec |
| Tab 6: Dataset Analysis | 20 sec |
| Tab 7: Project Info & Closing | 15 sec |
| **Total** | **~3 min 10 sec** (tezi se: **2:30** · details ke saath: **5:00 max**) |

---

### Opening (~15 sec)
> "Assalam-o-Alaikum everyone. Yeh mera **Movie Recommender System** project hai — ek complete end-to-end Machine Learning web app jo Python, scikit-learn, FastAPI aur Streamlit se banayi gayi hai. Is mein **9,742 MovieLens movies** (1902 se 2018 tak), **671 users ki 97,243 real ratings**, **9,525 verified links**, aur **45,432 TMDB cast-and-crew records** shamil hain. Main ab aapko har tab ka short live demo deta hoon."

---

### Tab 1 — Home & Discovery (~25 sec)
*(Action: Landing screen dikhayein, search bar mein `Toy Story` ya `Matrix` likhein, phir Filter expander khol kar `Top rated` ya `Popular` sort dikhayein.)*
> "Pehla tab hai **Home & Discovery**. Yahan user kisi bhi movie ko title se search kar sakta hai ya **Genre, Decade aur Rating** ke hisaab se filter kar sakta hai. Har card pe jo rating aur count nazar aa raha hai, woh sirf training partition se calculate hua hai taake koi data leakage na ho. Agar main *Toy Story* search karoon, to results foran aa jate hain, aur **Details & similar films** click karke seedha detail page khul jata hai."

---

### Tab 2 — Movie Details (~20 sec)
*(Action: `Toy Story (1995)` ya `The Matrix (1999)` par `Details & similar films` click karein.)*
> "Doosra tab **Movie Details** hai. Yahan verified metadata show hota hai — MovieLens ID, release year, genres, synopsis, runtime, director, top cast aur keywords. User **Add to my favorites** click karke movie ko 5-star favorite save kar sakta hai. Aur neeche foran 6 similar movies aati hain jin ke saath **Why this movie?** ki explanation bhi maujood hai."

---

### Tab 3 — Recommendations (~30 sec)
*(Action: **Recommendations** tab kholein, ek seed movie select karein, ek `Why this movie?` expand karein, phir doosra sub-tab `TMDB · 45,432 credits records` khol kar ID `862` pe `Find Similar by Cast & Crew` click karein.)*
> "Teesre tab **Recommendations** mein user different models switch kar sakta hai. Similar movies ke liye hamara selected model **TF-IDF Weighted Content** hai, kyunke yeh quality aur speed dono mein best hai — ek query sirf **0.925 milliseconds** mein solve hoti hai. Har card mein clearly likha hai ke **cosine similarity** vector ki qareebi hai, model ki accuracy nahi.  
> Doosre sub-tab mein **45,432 TMDB credits records** ke andar sirf **cast, director aur crew** ki base par similar movies dhoondi ja sakti hain."

---

### Tab 4 — Personalized Picks (~30 sec)
*(Action: **Personalized Picks** tab kholein, 2 movies add karein — jaise `Inception` 5.0 stars aur `The Matrix` 4.5 stars — aur updated recommendations dikhayein.)*
> "Chautha tab **Personalized Picks** hai. Agar user ne koi movie select nahi ki, to system **cold-start problem** ko safely handle karta hai. Jaise hi main 2 ya 3 movies ko 3 stars se zyada rate karta hoon, hamara validation winner **Hybrid model** live recommendations generate karta hai — jo **65% Item-Based Collaborative Filtering** aur **35% rich TF-IDF content** ko combine karta hai. Aur jo movies main ne khud rate ki hain, woh results se automatically remove ho jati hain."

---

### Tab 5 — Model Performance (~35 sec)
*(Action: **Model Performance** tab kholein, KPI cards aur `Ratings` chart dikhayein, phir tezi se `Experiments`, `Series proxy`, `Credits`, aur `Preprocessing` par click karein.)*
> "Paanchwa tab **Model Performance** completely real saved experiment results par chalta hai — koi hardcoded number nahi hai. **Chronological split** ke saath **647 test users** par (`rating ≥ 4.0`), hamara **Hybrid model** sab se upar raha: **Test NDCG@10 = 0.0992** aur **Hit Rate@10 = 43.1%**, jabke User-CF `0.0932`, Item-CF `0.0909`, SVD `0.0605`, aur Popularity `0.0549` tha. SVD explicit rating error **RMSE = 0.96** aur **MAE = 0.73** hai.  
> **Experiments** tab mein har run ka record hai, **Series proxy** mein TF-IDF ka **0.905 MRR@10** aur Sparse KNN se **92.5% overlap** verify hota hai (2x se zyada fast speed pe), **Credits** mein zero-leakage test se pata chalta hai ke sirf cast dekh kar bhi same director **31%** baar top 10 mein mil jata hai, aur **Preprocessing** mein saare cleaning steps audited hain."

---

### Tab 6 — Dataset Analysis (~20 sec)
*(Action: **Dataset Analysis** kholein aur `Catalog`, `Ratings`, aur `Cast & directors` sub-tabs dikhayein.)*
> "Chhata tab **Dataset Analysis** hamein asal dataset ki kahani dikhata hai — kaunse genres sab se zyada hain (Drama aur Comedy dominate karte hain, isliye TF-IDF use kiya), 1902 se 2018 tak releases ka trend, user-item matrix ki **sparsity** jis ki wajah se sparse matrices zaroori hain, aur TMDB ke top actors aur directors."

---

### Tab 7 — Project Info & Closing (~15 sec)
*(Action: **Project Info** kholein aur neeche System Architecture diagram dikhayein.)*
> "Aakhri tab **Project Info** mein poora architecture diagram, data sources, verified ID-mapping policy aur project limitations documented hain. Yeh tha mera **Movie Recommender System** ka live demo — shukriya! Agar koi sawal ho to main hazir hoon."

---

### Optional Extra Points (Agar 5 Min Pura Milein)
- **Model Performance → Tuning** dikha kar batayein ke validation grid ne `alpha = 0.65` aur unigrams `(1,1)` kyun select kiye.
- **ID Collision Catch:** `MovieLens ID 2 = Jumanji` aur `TMDB ID 2 = Ariel` hai — isi liye humne sirf verified `links` file ke through join kiya.
- Agar FastAPI Swagger (`/docs`) doosre tab mein khula ho to 10 second mein endpoints bhi dikha dein.
