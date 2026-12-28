# CineMatch v2 model card

**Intended use.** Educational recommendation of movies from a fixed catalog. Author credited in the project configuration is Muhammad Shaheer Tariq. The service is suitable for local demonstrations.

**Training.** The MovieLens catalog contributes 9,742 films. Kaggle links, metadata, keywords and credits enrich 9,525. The small sample contributes 97,243 compatible ratings. The deployed profile ranker fits 82,640 train and validation observations across 6,495 films. The held-out labels are absent from its index. See [source hashes](../reports/presentation_assets/07_preprocessing_summary/preprocessing_manifest.json).

**Artifacts.** The [manifest](../artifacts/indexes/production_manifest.json) routes item search to weighted TF-IDF and personalization to profile_hybrid.joblib. The hybrid combines min–max normalized item cosine (0.65) and TF-IDF profile similarity (0.35). Each score explanation reports its weighted parts. No favorites above three stars gives popularity. If positive favorites are all outside the fitted index, the app uses full-catalog TF-IDF. A mixed profile scores using supported favorites and excludes every seed.

**Validation and test.** The winner was selected by validation NDCG@10. Test ranking on 647 users yielded Precision@5/10 0.0801/0.0665, Recall@5/10 0.0624/0.0975, NDCG@5/10 0.0927/0.0992, Hit@10 0.4312, MRR@10 0.1807, coverage 0.0973 and genre ILD 0.7375. The selected model does not predict stars.

**Resources.** CPU training and comparison peaked at 596,048 KiB RSS here. The hybrid uses 4.82 MiB of array buffers. Mean profile retrieval took 1.35 ms in this run. Production performance depends on workload, worker count and hardware.

**Risks.** Historical availability, nonrandom feedback, English-language dominance, exposure bias and sparse feedback limit generalization. Chronology is per user. The ranking evaluation excludes 684 test events for cold items. Session choices remain in Streamlit session state. Loading a remote poster contacts image providers. No demographic profiling, access control or online feedback store is included. Avoid using these scores for decisions beyond film discovery.
