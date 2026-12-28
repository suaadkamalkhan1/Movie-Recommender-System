"""Safe parsers for stringified JSON/Python metadata and MovieLens titles.

IMPORTANT: Never uses eval(). Uses ast.literal_eval() with JSON fallback and
strict type checking to handle malformed records safely.
"""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any

_YEAR_PATTERN = re.compile(r"\s*\((\d{4})(?:\s*[-–]\s*\d{4})?\)\s*$")
_TRAILING_ARTICLE_PATTERN = re.compile(r"^(.*),\s+(The|A|An|La|Le|Les|Il|Der|Die|Das)$", re.IGNORECASE)
_WHITESPACE_PATTERN = re.compile(r"\s+")


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def safe_parse_list(value: Any) -> list[dict[str, Any]]:
    """Safely parse a stringified Python list-of-dicts or JSON array.

    Returns an empty list on missing, malformed, or non-list payloads.
    """
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if _is_missing(value):
        return []
    text = str(value).strip()
    if text in ("[]", "{}", "null", "None"):
        return []

    parsed: Any = None
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError, TypeError, MemoryError):
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            return []

    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def extract_names(value: Any, key: str = "name", max_items: int | None = None) -> list[str]:
    """Extract clean string values for ``key`` from a stringified list of dicts."""
    items = safe_parse_list(value)
    names: list[str] = []
    seen: set[str] = set()
    for item in items:
        raw = item.get(key)
        if not isinstance(raw, str):
            continue
        name = _WHITESPACE_PATTERN.sub(" ", raw).strip()
        if not name:
            continue
        lower = name.lower()
        if lower not in seen:
            seen.add(lower)
            names.append(name)
        if max_items is not None and len(names) >= max_items:
            break
    return names


def extract_top_cast(value: Any, top_n: int = 5) -> list[str]:
    """Extract top-billed cast names sorted by ``order`` (ascending)."""
    items = safe_parse_list(value)
    if not items:
        return []

    def sort_key(entry: dict[str, Any]) -> tuple[int, int]:
        order = entry.get("order")
        if isinstance(order, (int, float)) and not math.isnan(order):
            return (0, int(order))
        return (1, 999999)

    items_sorted = sorted(items, key=sort_key)
    names: list[str] = []
    seen: set[str] = set()
    for item in items_sorted:
        raw = item.get("name")
        if not isinstance(raw, str):
            continue
        name = _WHITESPACE_PATTERN.sub(" ", raw).strip()
        if not name:
            continue
        lower = name.lower()
        if lower not in seen:
            seen.add(lower)
            names.append(name)
        if len(names) >= top_n:
            break
    return names


def extract_crew_by_job(value: Any, job: str) -> list[str]:
    """Extract unique crew member names matching a specific ``job`` string."""
    target = job.strip().lower()
    items = safe_parse_list(value)
    names: list[str] = []
    seen: set[str] = set()
    for item in items:
        item_job = str(item.get("job", "")).strip().lower()
        if item_job != target:
            continue
        raw = item.get("name")
        if not isinstance(raw, str):
            continue
        name = _WHITESPACE_PATTERN.sub(" ", raw).strip()
        if name and name.lower() not in seen:
            seen.add(name.lower())
            names.append(name)
    return names


def extract_directors(value: Any) -> list[str]:
    """Extract director name(s) from TMDB crew payload."""
    return extract_crew_by_job(value, "Director")


def extract_crew_summary(value: Any) -> dict[str, Any]:
    """Extract structured crew fields and total crew count in a single pass."""
    items = safe_parse_list(value)
    directors: list[str] = []
    writers: list[str] = []
    producers: list[str] = []
    composers: list[str] = []
    cinematographers: list[str] = []
    seen_dir, seen_wri, seen_pro, seen_com, seen_cin = set(), set(), set(), set(), set()

    for item in items:
        raw_name = item.get("name")
        if not isinstance(raw_name, str):
            continue
        name = _WHITESPACE_PATTERN.sub(" ", raw_name).strip()
        if not name:
            continue
        low = name.lower()
        job = str(item.get("job", "")).strip().lower()
        if job == "director" and low not in seen_dir:
            seen_dir.add(low)
            directors.append(name)
        elif job in ("screenplay", "writer", "story", "novel") and low not in seen_wri:
            seen_wri.add(low)
            writers.append(name)
        elif job == "producer" and low not in seen_pro:
            seen_pro.add(low)
            producers.append(name)
        elif job in ("original music composer", "music") and low not in seen_com:
            seen_com.add(low)
            composers.append(name)
        elif job == "director of photography" and low not in seen_cin:
            seen_cin.add(low)
            cinematographers.append(name)

    return {
        "crew_count": len(items),
        "directors": directors,
        "writers": writers[:4],
        "producers": producers[:4],
        "composers": composers[:2],
        "cinematographers": cinematographers[:2],
    }


def extract_year_from_title(
    title: str,
    min_year: int = 1874,
    max_year: int = 2026,
) -> int | None:
    """Extract a 4-digit release year from a MovieLens-formatted title."""
    if _is_missing(title):
        return None
    match = _YEAR_PATTERN.search(str(title).strip())
    if not match:
        return None
    year = int(match.group(1))
    if min_year <= year <= max_year:
        return year
    return None


def clean_movielens_title(title: str, move_leading_article: bool = True) -> str:
    """Strip trailing ``(YYYY)`` and optionally restore leading articles."""
    if _is_missing(title):
        return ""
    stripped = _YEAR_PATTERN.sub("", str(title).strip()).strip()
    # Handle alternate titles like "Seven (a.k.a. Se7en)" softly — keep intact
    if move_leading_article and "(" not in stripped:
        m = _TRAILING_ARTICLE_PATTERN.match(stripped)
        if m:
            stripped = f"{m.group(2)} {m.group(1)}".strip()
    return _WHITESPACE_PATTERN.sub(" ", stripped).strip()


def split_genres_pipe(genres_str: Any, unknown_label: str = "(no genres listed)") -> list[str]:
    """Split a MovieLens pipe-delimited genre string and drop unknown placeholders."""
    if _is_missing(genres_str):
        return []
    tokens = [g.strip() for g in str(genres_str).split("|") if g.strip()]
    return [g for g in tokens if g.lower() != unknown_label.lower()]
