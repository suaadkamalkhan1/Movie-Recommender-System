"""CLI script to run feature selection, tuning, evaluation, and artifact export."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.benchmark import run_full_experiments


def main() -> None:
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        manifest = run_full_experiments()
    if manifest.get("ratings"):
        print("Ratings comparison", manifest["ratings"]["protocol"])
        for row in manifest["ratings"]["test"]:
            print(row["model_name"], row["validation_ndcg"], row["ndcg@10"], row["selected"])
    print("\n=== SELECTED PRODUCTION MODEL ===")
    print(manifest["selected_production_model"])
    print("\n=== TOP MOVIELENS RESULTS ===")
    for row in manifest["movielens_models"]:
        print(
            f"  {row['model_name']:42s} | MRR@10={row['mrr@10']} | NDCG@10={row['ndcg@10']} "
            f"| GenreAlign={row['genre_jaccard_align@10']} | Cov={row['catalog_coverage@10']} "
            f"| ILD={row['intra_list_diversity@10']} | Lat={row['latency_mean_ms']}ms"
        )
    print("\n=== CREDITS.CSV (45,432 TMDB MOVIES) RESULTS ===")
    for row in manifest["credits_models"]:
        print(
            f"  {row['model_name']:45s} | DirHit@10={row['dir_hit_rate@10']} "
            f"| DirMRR@10={row['dir_mrr@10']} | Lat={row['latency_mean_ms']}ms"
        )


if __name__ == "__main__":
    main()
