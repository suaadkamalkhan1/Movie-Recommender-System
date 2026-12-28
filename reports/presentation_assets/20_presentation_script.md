# Speaker notes · CineMatch

Allow about 10 minutes plus the live demonstration. Use the saved screenshots if a projector or network fails.

## 1. CineMatch

Imagine two viewers. One just watched Toy Story and wants a related film. The other has rated dozens of titles and wants something new. CineMatch supports both requests, and I evaluate each separately.

## 2. The research question

The original genre lookup produced many ties. At 9,742 items a dense double-precision similarity matrix alone would occupy about 724 MiB. The first engineering choice was to score one query at a time. The research question is whether combining signals improves ranking.

## 3. A shared application core

The inherited upgrade already had working sparse indexes and a shared service. The audit found that behavioral experiments ran only on fixtures and that the reported production choice was hardcoded. I connected real training, validation and artifact selection.

## 4. Seven input files

The full TMDB credits collection and the searchable catalog have different sizes. The other files are metadata, keywords and two mapping tables. I used the smaller ratings sample to run repeated experiments within the hardware budget.

## 5. Verify the film first

MovieLens movieId and TMDB id belong to separate namespaces. Matching integer values directly would silently attach unrelated films. I joined through links and required IMDb agreement. Nineteen candidate metadata matches failed that check. I kept those catalog titles without enrichment.

## 6. Genres and release dates

Films can have several genres, so the bars overlap. Common genres have weak distinguishing power. MovieLens dates span 1902 to 2018. The separate metadata file even contains forty dates after July 2017, so the usual cutoff is approximate.

## 7. The people behind films

John Wayne appears in the top five of 107 records. John Ford leads the director count with 68. Truncating the cast emphasizes lead collaborators while losing some supporting roles. Missing credits stay empty.

## 8. Sparse interactions

The median user rated seventy films. The median rated film has just four observations. An empty cell means we have no observed rating. This motivates sparse storage, caution around averages and evaluation based on observed positives.

## 9. Avoid future information

Snapshot vote statistics might include activity after a recommendation. They are useful for exploratory analysis but stay out of model features. Popularity is measured with the rating counts available during fitting.

## 10. Cleaning and exclusions

I parsed lists as literals with a JSON fallback. Duplicate credits keep the longest payload as a heuristic. Five duplicate title groups remain because distinct IDs can share a title. The cleaning log records each exclusion.

## 11. Feature experiments

Names become role-specific tokens. Rich TF-IDF with bigrams reached validation NDCG of 0.018530. Basic unigrams reached 0.018513, so the difference is small. Language lowered the score in the comparable unigram test. Extra fields do not guarantee better rankings.

## 12. Similar-film retrieval

A sparse dot product between unit vectors gives cosine similarity. Brute cosine KNN is another way to retrieve the same neighbors. LSA learns lower-dimensional directions from co-occurrence. None of these similarities is an accuracy percentage.

## 13. Behavioral models

Item CF looks for films with similar rater patterns. User CF aggregates ratings from nearby users. SVD factors a sparse centered matrix. For hybrid ranking I normalize the collaborative and content scores separately within each profile, then combine them.

## 14. Chronological validation

I kept events at the same timestamp together within each user. A positive is at least four stars. I excluded every previously seen film. Validation chooses settings, then I refit on training and validation. The test ranking is limited to users with eligible positives and films already in that fitted universe.

## 15. Choose on validation

I compared 28 validation configurations for the ratings task. The collaborative weight of 0.65 led, with 0.80 close behind. I froze the decision before scoring test. The gap between these weights is small enough to warrant repeated samples.

## 16. Rank unseen favorites

Hybrid led the test comparison. Its first ten contained a favorite for 279 of 647 eligible users. User CF was second by test NDCG. Content alone reached a wider range of films. Only SVD predicts stars, giving RMSE 0.9599 and MAE 0.7332.

## 17. What the proxies measure

Series labels come from title rules. A title-based system has an advantage. For a different check, I hid director tokens and asked whether cast alone retrieves another film by the same director. Full credits models already know the director, so their perfect hit rates are lookup checks.

## 18. Serving trade-offs

The hybrid costs more than item CF alone but remains practical on CPU. It improves ranking and expands coverage relative to item CF, while pure TF-IDF covers more titles. Retrieval timing excludes network calls and rendering. I can inspect the exact saved runs in the dashboard.

## 19. Live walkthrough

I will open a film, explain one neighbor and add it to favorites. In Personalized Picks I can show each part of the hybrid score. With no favorites the app uses historical popularity. The dashboard links the demo to the measured data.

## 20. Where the evidence ends

The hybrid was the strongest tested profile ranker on this split. Weighted TF-IDF supports the different task of finding similar films. The sample is historical, biased by exposure and incomplete for new items. My next evaluation would use multiple global time windows and measure cold items separately.
