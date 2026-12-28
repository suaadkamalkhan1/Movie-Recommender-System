# CineMatch viva practice · 55 questions and answers

## Problem and data

**1. What makes the project a ranking problem?** The output orders a small number of unseen titles for a viewer. Moving a relevant film up the list can improve the result even when list membership stays constant.

**2. Why maintain two recommendation paths?** Similar movies need a seed and a catalog index. Personalized ranking uses a history of preferences and a fitted rating universe.

**3. What did the handover reveal?** Ten working item indexes and six Streamlit views already existed. Ratings processing and evaluation were absent despite a progress checklist saying they were ready.

**4. Which files were already present?** MovieLens movies.csv and the local Kaggle credits.csv. The continuation added metadata, keywords, both links files and ratings_small.csv.

**5. Why use the small ratings file?** Its 100,004 events allow repeated fitting and full candidate ranking on the available CPU. Results describe this sample.

**6. Why are there two catalog sizes?** The title browser uses 9,742 MovieLens IDs. The credits explorer indexes 45,432 distinct TMDB IDs.

**7. How is Toy Story identified?** MovieLens 1 maps through links to TMDB 862. Metadata has IMDb tt0114709, which matches the numeric IMDb key.

**8. Why reject direct integer matching?** MovieLens movieId and TMDB id are assigned independently. The 2,796 shared integer values provide no guarantee of identity.

**9. What did IMDb verification change?** Of 9,544 catalog candidates found in metadata, 19 failed agreement. The pipeline accepted 9,525 matches.

**10. What happens to the other 217 movies?** A left join preserves them. They retain their MovieLens titles, genres and any known year.

**11. How many ratings survived?** The catalog includes 97,243 of 100,004 ratings. The other 2,761 concern movies outside the original catalog.

**12. Is July 2017 a strict release cutoff?** No. Forty parsed metadata dates are later. The original MovieLens titles also extend to 2018.

## Cleaning and exploration

**13. Why preserve duplicate titles?** Five raw title groups identify ten distinct IDs. Deleting by name would remove valid keys. The UI uses disambiguated labels.

**14. What is the credits deduplication rule?** Keep the longest combined cast and crew payload per TMDB ID. This removes 44 extra rows and treats length as an imperfect indication of completeness.

**15. What happens to malformed nested fields?** Safe literal parsing and JSON fallback accept lists of dictionaries. Unsupported payloads become empty lists.

**16. Why are cast count and cast features different?** The count measures all parsed entries. Features use up to five distinct names ordered by billing.

**17. Which people were most frequent?** John Wayne has 107 top-five appearances and John Ford has 68 directing credits in the processed credits data.

**18. How are unknown genres handled?** The 34 placeholder rows become empty genre lists with a missing-genre flag. A common placeholder would create spurious similarity.

**19. What happens to missing release years?** Twelve MovieLens rows have nullable years. No decade feature is emitted for them.

**20. What was the genre skew?** Drama appears in 4,361 films, compared with 87 for Film-Noir. Each film may contribute to multiple counts.

**21. How was sparsity calculated?** One minus 97,243 divided by the product of 671 users and 7,063 rated titles gives 97.95% unobserved cells.

**22. Why avoid imputing every missing rating as zero stars?** Missing feedback can reflect lack of exposure. Sparse storage uses zeros algebraically while the explicit error calculation uses observed stars only.

**23. What does the metadata correlation show?** Popularity and vote count have Spearman correlation about 0.894. Their ranks move together, without establishing causation.

**24. Why convert zero financial amounts to missing?** A zero in this snapshot can indicate unavailable information. Treating every such value as a real cost or revenue would distort summaries.

## Features and algorithms

**25. Why prefix names?** The token cast_tomhanks preserves the full name and role. It avoids matching on the word Tom alone.

**26. What information can normalization lose?** Removing non-ASCII letters can drop names or collapse different spellings. A multilingual tokenizer is a useful follow-up.

**27. How was year represented?** A decade token groups nearby eras and reduces the number of categories compared with exact years.

**28. Why exclude popularity from text features?** The snapshot popularity statistic could include future information. The popularity baseline counts fitting-partition observations only.

**29. Which text profile won validation?** Rich TF-IDF with 10,000 vocabulary slots, unigrams and bigrams and two genre repeats scored 0.018530 NDCG@10.

**30. Did more text always improve results?** No. Basic unigrams scored 0.018513 versus 0.009316 for basic plus overview and keywords. The winning rich variant only narrowly beat basic.

**31. What happened with language?** Adding a language token to rich unigrams reduced validation NDCG@10 from 0.015531 to 0.014790. Language remains available for display.

**32. What distinguishes BoW and TF-IDF?** BoW counts tokens. TF-IDF discounts common terms across documents and the chosen implementation compresses repeated counts through log TF.

**33. What does cosine similarity measure?** The angle between vectors through a normalized dot product. On unit vectors it equals the dot product. It cannot estimate satisfaction directly.

**34. Is cosine KNN an independent learned representation?** No. The fitted TF-IDF vectors and ranking criterion are equivalent. The implementations averaged 92.5% top-ten item overlap, with ties capable of changing membership.

**35. What do LSA embeddings represent?** A truncated decomposition of the document-term matrix maps text to latent coordinates. The profile comparison selected 96 dimensions. The separate series search selected 150.

**36. Why defer a pretrained transformer?** The reference study targets modest CPU and memory use. LSA gives a low-rank semantic baseline without a pretrained model download. No transformer score was measured.

**37. How does item CF avoid a square similarity matrix?** The normalized item-by-user matrix first projects favorite weights into user space. Multiplying back by that matrix gives one item score vector.

**38. How does user CF work here?** Compute affinities between the viewer's positive profile and historical users, exclude the same training user and average neighbor ratings with similarity weights. Validation chose 30 neighbors.

**39. How does SVD predict a star value?** Center observed ratings around each user mean, learn latent factors, add the mean back to the factor dot product and clip predictions to the observed star range.

**40. What happens with an unknown SVD item?** Use the known user's fitted mean. An unknown user receives the global fitting mean.

**41. What is the hybrid formula?** Multiply min–max scaled item CF by 0.65 and scaled TF-IDF by 0.35, then add the scores for each aligned candidate.

**42. Why normalize before blending?** Raw collaborative and text scores have different scales. Scaling within the profile makes the chosen weight meaningful. Constant vectors contribute zero after scaling.

## Evaluation and deployment

**43. How are simultaneous ratings split?** The splitter chooses the nearest legal boundaries between timestamp groups. Histories with fewer than three distinct times remain in training.

**44. What are the split sizes?** There are 68,053 training, 14,587 validation and 14,603 test events. Finalists refit on 82,640 observations.

**45. What temporal risk remains?** Splits are per viewer. Another viewer’s later activity can still enter the fitting data. Global forward splits would test a different deployment scenario.

**46. What qualifies as relevant?** An unseen held-out rating of at least four stars for a fitted movie. Users need at least one eligible positive. Test ranking includes 647 users and excludes 684 cold-item events.

**47. How do precision and recall differ?** Precision divides hits by the requested list length. Recall divides by the user's eligible relevant count. Hybrid test values at ten are 0.0665 and 0.0975.

**48. Why select on NDCG@10?** It rewards early hits and multiple positives, with an ideal ordering as the denominator. Hybrid scored 0.1171 on validation and 0.0992 on test.

**49. What does Hit@10 of 0.4312 mean?** At least one eligible held-out favorite appeared for 279 of 647 users. This does not mean 43% of recommended films were hits.

**50. What does MRR measure?** It averages reciprocal first-hit positions, with zero for no hit. Hybrid test MRR@10 was 0.1807.

**51. Which model predicts explicit stars?** Centered SVD with 32 factors. Its test RMSE was 0.959875 and MAE 0.733226 over all 14,603 events.

**52. What did the hybrid sacrifice?** Coverage was 9.73% against TF-IDF’s 18.77%. Hybrid ILD was 0.7375, below user CF’s 0.7938. Coverage measures reach across lists and ILD measures genre variation within lists.

**53. Why separate the series and credits results?** Titles supply cues for the series labels. The cast-only director test withholds the director and records a 0.31 hit rate. Full crew lookup includes the target. Neither proxy measures preference directly.

**54. How do you explain a cold-start result?** No positive favorites gives historical popularity. A positive profile entirely outside the fitted sample uses the full-catalog content index. All rated seeds remain excluded.

**55. How can an examiner verify the deployed result?** Inspect Model Performance → Experiments, compare the selected manifest to the validation table, then run notebook 09 or the replay test. The service loads the same joblib artifact and the tests check ranking, filtering and UI behavior.
