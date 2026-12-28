"""Reproducible chronological rating splits and transparent non-rating proxy benchmarks."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd


def chronological_rating_split(
    ratings_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    min_user_ratings: int = 5,
    user_col: str = "userId",
    time_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-user chronological train/val/test split preventing future interaction leakage.

    Users with fewer than ``min_user_ratings`` are placed entirely in train so they
    cannot leak or produce degenerate validation/test metrics.
    """
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("Split fractions must be positive and leave a test partition")
    df = ratings_df.sort_values([user_col, time_col], kind="stable")
    train_parts, val_parts, test_parts = [], [], []
    for _, group in df.groupby(user_col, sort=False):
        n = len(group)
        # Do not split simultaneous events. Choose the closest legal block boundaries.
        times = group[time_col].to_numpy()
        cuts = np.flatnonzero(times[1:] != times[:-1]) + 1
        if n < min_user_ratings or len(cuts) < 2:
            train_parts.append(group)
            continue
        n_train = int(min(cuts[:-1], key=lambda c: abs(c - n * train_ratio)))
        end = min(cuts[cuts > n_train], key=lambda c: abs(c - n * (train_ratio + val_ratio)))
        n_val = int(end) - n_train
        train_parts.append(group.iloc[:n_train])
        val_parts.append(group.iloc[n_train : n_train + n_val])
        test_parts.append(group.iloc[n_train + n_val :])

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else df.iloc[:0].copy()
    val_df = pd.concat(val_parts, ignore_index=True) if val_parts else df.iloc[:0].copy()
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else df.iloc[:0].copy()
    return train_df, val_df, test_df


# Explicit rule-based franchise extraction for transparent title-series proxy benchmark
_FRANCHISE_PATTERNS: list[tuple[str, str]] = [
    ("Toy Story", r"^toy story\b"),
    ("Star Wars", r"^star wars\b"),
    ("The Lord of the Rings", r"^the lord of the rings\b"),
    ("The Hobbit", r"^the hobbit\b"),
    ("Harry Potter", r"^harry potter\b"),
    ("The Matrix", r"^the matrix\b"),
    ("Jurassic Park/World", r"^jurassic (park|world)\b"),
    ("Back to the Future", r"^back to the future\b"),
    ("The Godfather", r"^the godfather\b"),
    ("Terminator", r"^(the )?terminator\b"),
    ("Indiana Jones", r"^(raiders of the lost ark|indiana jones)\b"),
    ("Bourne", r"^the bourne\b|^jason bourne\b"),
    ("Shrek", r"^shrek\b"),
    ("Mission: Impossible", r"^mission:\s*impossible\b"),
    ("Spider-Man", r"^spider-man\b|^the amazing spider-man\b"),
    ("X-Men", r"^x-men\b|^x2\b"),
    ("Pirates of the Caribbean", r"^pirates of the caribbean\b"),
    ("Die Hard", r"^die hard\b|^live free or die hard\b"),
    ("Lethal Weapon", r"^lethal weapon\b"),
    ("Scream", r"^scream\b"),
    ("Saw", r"^saw(\s|$|:)"),
    ("Iron Man", r"^iron man\b"),
    ("Ice Age", r"^ice age\b"),
    ("Madagascar", r"^madagascar\b"),
    ("Despicable Me", r"^despicable me\b"),
    ("Kung Fu Panda", r"^kung fu panda\b"),
    ("Twilight", r"^twilight\b|^the twilight saga\b"),
    ("The Hunger Games", r"^the hunger games\b"),
    ("Fast & Furious", r"^(the )?fast (and|&) (the )?furious\b|^2 fast 2 furious\b|^fast five\b|^furious 7\b"),
    ("Ocean's", r"^ocean's (eleven|twelve|thirteen)\b"),
    ("Kill Bill", r"^kill bill\b"),
    ("Alien", r"^alien(\s|$|s\b|3\b|\^3|:\s*resurrection)"),
    ("Predator", r"^predator(s|\s2|$)"),
    ("Rocky", r"^rocky(\s+[ivx2345]|$|\s+balboa)"),
    ("Rambo", r"^(first blood|rambo)\b"),
    ("The Dark Knight / Batman", r"^batman\b|^the dark knight\b"),
    ("Superman", r"^superman\b"),
    ("Home Alone", r"^home alone\b"),
    ("Men in Black", r"^men in black\b"),
    ("Ghostbusters", r"^ghostbusters\b"),
    ("Nightmare on Elm Street", r"^a nightmare on elm street\b|^wes craven's new nightmare\b"),
    ("Friday the 13th", r"^friday the 13th\b"),
    ("Halloween", r"^halloween(\s+[ivx2345678h]|$|\s+h20)"),
    ("Mad Max", r"^mad max\b"),
    ("Rush Hour", r"^rush hour\b"),
    ("Taken", r"^taken(\s+[23]|$)"),
    ("Before Trilogy", r"^before (sunrise|sunset|midnight)$"),
    ("Three Colours", r"^three colors:\s*(blue|white|red)"),
    ("Finding Nemo/Dory", r"^finding (nemo|dory)$"),
    ("Cars", r"^cars(\s+[23]|$)"),
    ("Monsters, Inc.", r"^monsters,?\s*(inc\.?|university)$"),
]


def build_franchise_proxy_benchmark(movies_df: pd.DataFrame) -> dict[str, Any]:
    """Construct a reproducible movie-series proxy benchmark from ``movies.csv``.

    Clearly disclosed as a **structural proxy** (NOT user preference ratings).
    Models that consume ``title`` tokens receive lexical overlap advantage; this
    is explicitly flagged in all evaluation tables.
    """
    franchise_to_ids: dict[str, list[int]] = defaultdict(list)
    titles = movies_df["title_clean"].fillna("").astype(str).tolist()
    mids = movies_df["movieId"].astype(int).tolist()

    compiled = [(name, re.compile(pat, re.IGNORECASE)) for name, pat in _FRANCHISE_PATTERNS]
    for mid, title in zip(mids, titles):
        for fname, rx in compiled:
            if rx.search(title):
                franchise_to_ids[fname].append(mid)
                break

    # Keep only franchises with >= 2 actual movies in catalog
    valid_groups = {k: sorted(v) for k, v in franchise_to_ids.items() if len(v) >= 2}
    queries: dict[int, set[int]] = {}
    for _, ids in valid_groups.items():
        id_set = set(ids)
        for mid in ids:
            queries[mid] = id_set - {mid}

    return {
        "name": "franchise_series_proxy",
        "description": (
            "Rule-based movie series / sequel retrieval benchmark derived from real MovieLens titles. "
            "Proxy only (not user ratings). Title-aware models benefit lexically; genre-only models do not."
        ),
        "n_franchises": len(valid_groups),
        "n_queries": len(queries),
        "groups": valid_groups,
        "queries": queries,
    }


def build_credits_director_benchmark(
    credits_df: pd.DataFrame,
    sample_size: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a zero-title-leakage cross-field benchmark on TMDB ``credits.csv``.

    Evaluates whether a movie's **top cast** retrieves other films by the **exact
    same director** (a real structural collaboration signal). Only directors with
    >= 3 films that also have cast info are eligible queries.
    """
    dir_to_ids: dict[str, list[int]] = defaultdict(list)
    for tid, dirs, has_cast in zip(
        credits_df["tmdb_id"].astype(int).tolist(),
        credits_df["directors"].tolist(),
        credits_df["has_cast"].tolist(),
    ):
        if not has_cast:
            continue
        if isinstance(dirs, list):
            d_list = dirs
        elif hasattr(dirs, "__iter__") and not isinstance(dirs, (str, bytes)):
            d_list = list(dirs)
        else:
            d_list = []
        for d in d_list:
            dir_to_ids[str(d)].append(tid)

    eligible_queries: list[tuple[int, set[int]]] = []
    seen_q: set[int] = set()
    for _, ids in dir_to_ids.items():
        if len(ids) >= 3:
            id_set = set(ids)
            for tid in ids:
                if tid not in seen_q:
                    seen_q.add(tid)
                    eligible_queries.append((tid, id_set - {tid}))

    rng = np.random.default_rng(seed)
    if len(eligible_queries) > sample_size:
        chosen_idx = rng.choice(len(eligible_queries), size=sample_size, replace=False)
        chosen = [eligible_queries[int(i)] for i in sorted(chosen_idx)]
    else:
        chosen = eligible_queries

    return {
        "name": "credits_cast_to_director_proxy",
        "description": (
            "Cross-field real-world benchmark on credits.csv: query by cast-only vector "
            "and check if top-K neighbors share the exact same director (who is NOT in the input vector)."
        ),
        "n_eligible_queries": len(eligible_queries),
        "n_sampled_queries": len(chosen),
        "queries": {tid: rel for tid, rel in chosen},
    }


def split_franchises(benchmark, seed=42):
    """Hold out entire series to keep related installments in the same partition."""
    groups = benchmark["groups"]
    names = np.random.default_rng(seed).permutation(sorted(groups))
    cut = max(1, int(len(names) * 0.7))
    def subset(series):
        selected = {str(k): groups[k] for k in series}
        queries = {i: benchmark["queries"][i] for ids in selected.values() for i in ids}
        return dict(benchmark, groups=selected, queries=queries,
                    n_franchises=len(selected), n_queries=len(queries))
    return subset(names[:cut]), subset(names[cut:])
