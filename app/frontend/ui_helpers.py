"""Shared UI styling, safe HTML escaping, and reusable cinematic card components."""

from __future__ import annotations

import html
import streamlit as st

CINEMA_CSS = """
<style>
:root {
    --bg-deep: #0a0a0f;
    --bg-surface: #12121a;
    --bg-elevated: #181824;
    --bg-glass: rgba(255, 255, 255, 0.035);
    --border-subtle: rgba(255, 255, 255, 0.09);
    --accent-gold: #f5c518;
    --accent-gold-soft: rgba(245, 197, 24, 0.14);
    --accent-red: #e50914;
    --accent-teal: #2dd4bf;
    --text-primary: #f3f4f6;
    --text-muted: #9ca3af;
    --text-dim: #6b7280;
    --radius-card: 14px;
    --radius-pill: 999px;
}

.stApp {
    background-color: var(--bg-deep) !important;
    color: var(--text-primary) !important;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
    max-width: 1320px;
}

section[data-testid="stSidebar"] {
    background-color: #0d0d15 !important;
    border-right: 1px solid var(--border-subtle) !important;
}

#MainMenu, footer { visibility: hidden; }

.cm-hero {
    background: #111119;
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 2.2rem 2.4rem;
    margin-bottom: 1.6rem;
    position: relative;
    overflow: hidden;
}
.cm-hero::after {
    content: "";
    position: absolute;
    left: 0; right: 0; bottom: 0; height: 2px;
    background: var(--accent-gold);
    opacity: 0.7;
}
.cm-hero-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--accent-gold);
    margin-bottom: 0.45rem;
}
.cm-hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    color: var(--text-primary);
    letter-spacing: -0.025em;
    margin: 0 0 0.4rem 0;
    line-height: 1.15;
}
.cm-hero-sub {
    color: var(--text-muted);
    font-size: 1rem;
    margin: 0;
    max-width: 760px;
}

.cm-section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 0.55rem;
    margin: .2rem 0 .3rem;
}
.cm-section-title {
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0;
}
.cm-section-meta {
    font-size: 0.78rem;
    color: var(--text-muted);
    background: var(--bg-glass);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-pill);
    padding: 0.2rem 0.7rem;
}

.cm-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-card);
    overflow: hidden;
    margin-bottom: 0.55rem;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.cm-card:hover {
    border-color: rgba(245, 197, 24, 0.45);
    transform: translateY(-2px);
}
.cm-poster {
    height: 132px;
    padding: 0.85rem 1rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
}
.cm-poster-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.cm-rank-badge {
    background: rgba(10, 10, 15, 0.78);
    border: 1px solid rgba(255,255,255,0.14);
    color: var(--accent-gold);
    font-size: 0.72rem;
    font-weight: 800;
    padding: 2px 8px;
    border-radius: 6px;
}
.cm-year-badge {
    background: rgba(10, 10, 15, 0.72);
    color: #e5e7eb;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 6px;
}
.cm-poster-monogram {
    font-size: 1.85rem;
    font-weight: 800;
    color: rgba(255,255,255,0.88);
    letter-spacing: 0.04em;
    line-height: 1;
}
.cm-card-body {
    padding: 0.9rem 1rem 1rem;
}
.cm-card-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.3;
    min-height: 2.55em;
    margin-bottom: 0.45rem;
}
.cm-chip {
    display: inline-block;
    background: var(--accent-gold-soft);
    border: 1px solid rgba(245, 197, 24, 0.25);
    color: var(--accent-gold);
    border-radius: var(--radius-pill);
    padding: 1px 8px;
    font-size: 0.69rem;
    font-weight: 600;
    margin: 2px 3px 2px 0;
}
.cm-chip-neutral {
    background: rgba(255,255,255,0.06);
    border-color: rgba(255,255,255,0.12);
    color: #d1d5db;
}
.cm-score-row {
    display: flex;
    justify-content: space-between;
    font-size: 0.74rem;
    color: var(--text-muted);
    margin-top: 0.55rem;
}
.cm-score-val {
    color: var(--accent-gold);
    font-weight: 700;
}
.cm-bar-bg {
    height: 4px;
    background: rgba(255,255,255,0.08);
    border-radius: var(--radius-pill);
    overflow: hidden;
    margin-top: 0.25rem;
}
.cm-bar-fill {
    height: 4px;
    background: var(--accent-gold);
    border-radius: var(--radius-pill);
}

.cm-kpi {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 1rem 1.1rem;
    text-align: center;
}
.cm-kpi-val {
    font-size: 1.75rem;
    font-weight: 800;
    color: var(--accent-gold);
    line-height: 1.1;
}
.cm-kpi-label {
    font-size: 0.72rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.09em;
    margin-top: 0.3rem;
}

.cm-notice {
    background: rgba(245, 197, 24, 0.08);
    border-left: 3px solid var(--accent-gold);
    border-radius: 6px;
    padding: 0.75rem 1rem;
    font-size: 0.86rem;
    color: #e5e7eb;
    margin: 0.8rem 0 1rem;
}
.cm-footer {
    margin-top: 3rem;
    padding-top: 1.2rem;
    border-top: 1px solid var(--border-subtle);
    text-align: center;
    color: var(--text-dim);
    font-size: 0.8rem;
}
.block-container { padding-top: 4.25rem !important; }
.cm-hero {
    background: radial-gradient(ellipse at 95% 120%, #7b3d2855, transparent 55%),
                linear-gradient(110deg,#171922 30%,#211722);
    padding: 1.65rem 2rem; margin-bottom: 0.65rem;
}
.cm-hero::before {
    content: ""; position: absolute; inset: -50% -3% -50% 78%; transform: rotate(17deg);
    background: repeating-linear-gradient(90deg,#efbe551f 0 2px, transparent 2px 13px);
    pointer-events: none;
}
.cm-hero h1 { font-size: clamp(1.8rem,4vw,3.1rem); padding: .15rem 0; }
.cm-hero-sub { max-width: min(86%, 44rem); line-height: 1.5; }
.cm-poster { aspect-ratio: 2/3; height: auto; max-height: 390px; width: 100%; padding: .75rem; }
.cm-art { position: absolute; inset: 0; background-size: cover; background-position: center 35%; }
.cm-poster-top { position: relative; z-index: 1; }
.cm-poster-monogram { margin: auto; font-size: 3rem; opacity: .65; }
.cm-film-meta { color: #b9becb; font-size: .8rem; margin: .4rem 0; }
.cm-card-body { padding: 1rem; }
.cm-card-title { min-height: 2.5em; font-size: 1.04rem; }
.cm-chip { color: #f6d990; background: #dbad4714; border-color: #dbad4730; }
.cm-kpi-label, .cm-footer { color: #adb2bd; }
@media (max-width: 760px) {
    .cm-hero { padding: 1.2rem; }
    .cm-hero-sub { max-width: 100%; font-size: .9rem; }
    .cm-card { display: grid; grid-template-columns: 36% 1fr; }
    .cm-poster { height: 100%; min-height: 180px; padding: .35rem; }
    .cm-year-badge { display: none; }
    .cm-card-body { align-self: center; padding: .75rem; }
    .cm-kpi { padding: .45rem; }
}
</style>
"""

GENRE_COLORS: dict[str, str] = {
    "Action": "#3b1518",
    "Adventure": "#1a2f2a",
    "Animation": "#2a2042",
    "Children": "#2e2a16",
    "Comedy": "#332612",
    "Crime": "#1c222d",
    "Documentary": "#182b2e",
    "Drama": "#1d1b30",
    "Fantasy": "#2c1b3d",
    "Film-Noir": "#191a1f",
    "Horror": "#2e1217",
    "IMAX": "#122638",
    "Musical": "#321a30",
    "Mystery": "#1a2433",
    "Romance": "#361826",
    "Sci-Fi": "#112838",
    "Thriller": "#261b24",
    "War": "#26251b",
    "Western": "#312217",
    "Unlisted": "#1f2229",
}


def inject_theme() -> None:
    st.markdown(CINEMA_CSS, unsafe_allow_html=True)


def esc(text: object) -> str:
    """Safely HTML-escape any dynamic string before rendering in markup."""
    return html.escape(str(text) if text is not None else "", quote=True)


def title_monogram(title: str) -> str:
    words = [w for w in str(title).replace(":", " ").split() if w and w[0].isalnum()]
    if not words:
        return "MR"
    if len(words) == 1:
        return words[0][:2].upper()
    return (words[0][0] + words[1][0]).upper()


def render_movie_card(movie: dict, rank: int | None = None, score_label: str = "Vector Similarity") -> None:
    """Render a clean, XSS-safe cinematic movie card."""
    title = esc(movie.get("display_title", movie.get("title_clean", "Untitled")))
    year = esc(movie["release_year"]) if movie.get("release_year") else "—"
    primary_g = movie.get("primary_genre", "Unlisted")
    bg = GENRE_COLORS.get(primary_g, "#1d1b30")
    mono = esc(title_monogram(movie.get("title_clean", "MR")))
    genres = movie.get("genres") or []
    chips = "".join(f"<span class='cm-chip'>{esc(g)}</span>" for g in genres[:3])
    if len(genres) > 3:
        chips += f"<span class='cm-chip cm-chip-neutral'>+{len(genres) - 3}</span>"
    if not chips:
        chips = "<span class='cm-chip cm-chip-neutral'>Unlisted</span>"

    rank_html = f"<span class='cm-rank-badge'>#{rank}</span>" if rank is not None else f"<span class='cm-rank-badge'>ID {esc(movie.get('movieId'))}</span>"
    score_html = ""
    images = [esc(movie[key]) for key in ("poster_url", "poster_fallback") if movie.get(key)]
    covers = ", ".join(f"url(&quot;{url}&quot;)" for url in images) or "none"
    count = movie.get("rating_count")
    meta = f"★ {movie['rating_mean']:.2f} / 5 · {count:,} ratings" if count else esc(primary_g)
    if movie.get("ranking_score") is not None:
        score_html = (f"<div class='cm-score-row'><span>Ranking score</span>"
                      f"<span class='cm-score-val'>{movie['ranking_score']:.3f}</span></div>")
    elif movie.get("similarity_score") is not None:
        sc = max(0.0, min(1.0, float(movie["similarity_score"])))
        pct = int(round(sc * 100))
        score_html = (
            f"<div class='cm-score-row'><span>{esc(score_label)}</span>"
            f"<span class='cm-score-val'>{sc:.3f}</span></div>"
            f"<div class='cm-bar-bg'><div class='cm-bar-fill' style='width:{pct}%'></div></div>"
        )

    st.markdown(
        f"<div class='cm-card'>"
        f"  <div class='cm-poster' style='background:{bg};'>"
        f"    <div class='cm-poster-top'>{rank_html}<span class='cm-year-badge'>{year}</span></div>"
        f"    <div class='cm-poster-monogram'>{mono}</div>"
        f"    <div class='cm-art' style='background-image:{covers}'></div>"
        f"  </div>"
        f"  <div class='cm-card-body'>"
        f"    <div class='cm-card-title'>{title}</div>"
        f"    <div class='cm-film-meta'>{meta}</div><div>{chips}</div>"
        f"    {score_html}"
        f"  </div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_kpi(value: str, label: str) -> None:
    st.markdown(
        f"<div class='cm-kpi'><div class='cm-kpi-val'>{esc(value)}</div>"
        f"<div class='cm-kpi-label'>{esc(label)}</div></div>",
        unsafe_allow_html=True,
    )
