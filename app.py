"""Movie Recommender System — Upgraded Cinematic Multi-Page Application.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from app.frontend.dashboard import render_performance_dashboard, render_data_dashboard
from app.frontend.ui_helpers import esc, inject_theme, render_movie_card
from src.recommendation.service import RecommendationService
from src.utils.config import resolve_path

st.set_page_config(
    page_title="Movie Recommender System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="auto",
)
inject_theme()


@st.cache_resource(show_spinner="Loading Movie Recommender System models and catalog…")
def load_service() -> RecommendationService:
    return RecommendationService()


try:
    svc = load_service()
except (FileNotFoundError, ValueError, KeyError):
    st.error("Model files are missing or out of sync. Follow the README setup steps, then restart Streamlit.")
    st.stop()


def open_details(mid):
    st.session_state["selected_movie_id"] = mid
    st.session_state["navigation"] = "Movie Details"
    st.session_state.pop("detail_query", None)
    st.session_state.pop("detail_movie", None)


def details_button(movie, prefix):
    mid = movie["movieId"]
    st.button("Details & similar films", key=f"{prefix}_{mid}", on_click=open_details,
              args=(mid,), width="stretch")

stats = svc.get_stats()

# ── SIDEBAR NAVIGATION ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<div style='padding:0.4rem 0 0.8rem;'>"
        "<div style='font-size:1.3rem; font-weight:800; color:#f5c518; letter-spacing:-0.02em; line-height:1.25;'>🎬 Movie Recommender System</div>"
        "<div style='font-size:0.76rem; color:#9ca3af;'>End-to-End ML Recommender</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigation",
        options=[
            "Home & Discovery",
            "Movie Details",
            "Recommendations",
            "Personalized Picks",
            "Model Performance",
            "Dataset Analysis",
            "Project Info",
        ],
        key="navigation", label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption(
        f"**Catalog:** {stats['movielens_movies']:,} MovieLens titles  \n"
        f"**Credits:** {stats['tmdb_credits_unique']:,} TMDB records  \n"
        f"**Genres:** {stats['unique_genres']} real genres  \n"
        f"**Span:** {stats['year_min']}–{stats['year_max']}"
    )
    st.markdown("---")
    st.caption(f"Similar movies · **{svc.selection['movie_recommender']}**")
    if stats["profile_model"]:
        st.caption(f"Personalized picks · **{stats['profile_model'].upper()}**")


def render_home() -> None:
    st.markdown(
        "<div class='cm-hero'>"
        "<div class='cm-hero-eyebrow'>Movie Recommender System &nbsp; / &nbsp; Discovery</div>"
        "<h1 class='cm-hero-title'>Find your next film</h1>"
        f"<p class='cm-hero-sub'>Browse {stats['movielens_movies']:,} films from "
        f"{stats['year_min']} to {stats['year_max']}. Explore similar films "
        "or rate a few titles in Personalized Picks.</p></div>",
        unsafe_allow_html=True,
    )
    query = st.text_input("Search by movie title", placeholder="Search films by title…", label_visibility="collapsed")
    if query.strip():
        hits = svc.search_movies(query, limit=9)
        if not hits:
            st.info(f"No movies matched '{query}'.")
        else:
            st.caption(f"Showing top {len(hits)} matches for **{query.strip()}**")
            cols = st.columns(3)
            for idx, m in enumerate(hits):
                with cols[idx % 3]:
                    render_movie_card(m)
                    details_button(m, "home_sim")
        return

    with st.expander("Filter by genre, era or rating · Change page"):
        f1, f2, f3, f4 = st.columns([2, 1.5, 1.5, 1])
        with f1:
            genre = st.selectbox("Genre", ["All"] + svc.all_genres, index=0)
        with f2:
            decade = st.selectbox("Decade", ["All"] + svc.all_decades, index=0)
        with f3:
            choices = ["popular", "top_rated"] if stats["ratings"] else []
            sort_by = st.selectbox("Sort By", choices + ["discovery", "newest", "oldest", "title"], format_func=lambda s: {
                "popular": "Popular · most ratings",
                "top_rated": "Top rated · 20+ votes",
                "discovery": "Discovery Baseline",
                "newest": "Newest First",
                "oldest": "Oldest First",
                "title": "Alphabetical (A–Z)",
            }[s])
        with f4:
            page_num = st.number_input("Page", min_value=1, value=1, step=1, key=f"page_{genre}_{decade}_{sort_by}")

    listing = svc.list_movies(genre=genre, decade=decade, sort_by=sort_by, page=int(page_num), page_size=12)
    heading = {"popular": "Popular films", "top_rated": "Top rated · 20+ votes",
               "newest": "Newest first", "oldest": "Oldest first", "title": "All titles",
               "discovery": "Discovery by era and genres"}[sort_by]
    st.markdown(f"<div class='cm-section-head'><strong>{heading}</strong>"
                f"<span class='cm-section-meta'>{listing['total']:,} films · Page {int(page_num)}</span></div>",
                unsafe_allow_html=True)
    if not listing["items"]:
        st.warning("No movies match these filters.")
    else:
        for row_start in range(0, len(listing["items"]), 3):
            cols = st.columns(3)
            for offset, movie in enumerate(listing["items"][row_start : row_start + 3]):
                with cols[offset]:
                    render_movie_card(movie)
                    details_button(movie, "browse")


def render_movie_details() -> None:
    st.markdown(
        "<div class='cm-hero'>"
        "<div class='cm-hero-eyebrow'>Catalog Inspector</div>"
        "<h1 class='cm-hero-title'>Movie Details</h1>"
        "<p class='cm-hero-sub'>Inspect verified metadata attributes and explore explainable similar titles.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    q = st.text_input("Find a movie", value="", key="detail_query", placeholder="Type a title (e.g. Spirited Away, Pulp Fiction, Toy Story)…")
    if q.strip():
        candidates = svc.search_movies(q, limit=25)
    else:
        default_hits = svc.search_movies("Toy Story", limit=5) + svc.list_movies(sort_by="discovery", page=1, page_size=15)["items"]
        current = svc.get_movie(st.session_state.get("selected_movie_id", -1))
        if current:
            default_hits.insert(0, current)
        seen = set()
        candidates = []
        for c in default_hits:
            if c["movieId"] not in seen:
                seen.add(c["movieId"])
                candidates.append(c)

    if not candidates:
        st.info("No matching movies found.")
        return

    labels = {c["movieId"]: c["unique_label"] for c in candidates}
    default_id = st.session_state.get("selected_movie_id")
    default_idx = list(labels.keys()).index(default_id) if default_id in labels else 0
    picked_id = st.selectbox("Select Movie", key="detail_movie", options=list(labels.keys()), index=default_idx, format_func=lambda mid: labels[mid])
    st.session_state["selected_movie_id"] = picked_id

    movie = svc.get_movie(picked_id)
    if movie is None:
        st.error("Movie not found.")
        return

    left, right = st.columns([1, 2.2])
    with left:
        render_movie_card(movie)
    with right:
        st.markdown(f"### {movie['display_title']}")
        st.markdown(
            f"- **MovieLens ID:** `{movie['movieId']}`  \n"
            f"- **Original CSV Title:** `{movie['title_raw']}`  \n"
            f"- **Release Year / Decade:** `{movie['release_year'] or 'Unknown'}` / `{movie['decade']}`  \n"
            f"- **Genres:** {', '.join(movie['genres']) if movie['genres'] else 'Unlisted'}  \n"
            f"- **Duplicate Title Flag:** `{movie['has_duplicate_title']}`"
        )
        if movie.get("overview"):
            st.write(movie["overview"])
        else:
            st.caption("No verified synopsis available for this title.")
        if movie.get("runtime"):
            st.caption(f"{movie['runtime']} minutes · {movie.get('original_language', '').upper()}")
        for field, label in (("directors", "Directed by"), ("top_cast", "Starring"), ("keywords", "Themes")):
            if movie[field]:
                st.write(f"**{label}**  " + ", ".join(movie[field][:7]))
        if st.button("Add to my favorites", key=f"favorite_{picked_id}"):
            st.session_state.setdefault("liked_movies", {})[picked_id] = 5.0
            st.success("Saved as five stars in Personalized Picks.")
    st.markdown("### Similar movies")
    recs = svc.recommend_similar(picked_id, top_n=6)
    if recs and recs["recommendations"]:
        cols = st.columns(3)
        for idx, rec in enumerate(recs["recommendations"]):
            with cols[idx % 3]:
                render_movie_card(rec, rank=idx + 1, score_label="Cosine Similarity")
                with st.expander("Why this movie?"):
                    st.write(rec["explanation"])


def render_seed_recommendations() -> None:
    c1, c2 = st.columns([2, 1.4])
    with c1:
        q = st.text_input("Search seed movie", placeholder="e.g. Matrix, Dark Knight, Star Wars, Shrek…", key="rec_q")
    with c2:
        model_opts = {m["model_key"]: m["display_name"] for m in svc.get_models_info()}
        model_key = st.selectbox("Model", options=list(model_opts.keys()), format_func=lambda k: model_opts[k])

    if q.strip():
        cands = svc.search_movies(q, limit=25)
    else:
        current = svc.get_movie(st.session_state.get("selected_movie_id", -1))
        cands = [current] if current else []
        for seed_t in ("Toy Story", "The Matrix", "Inception", "The Godfather", "The Dark Knight", "Pulp Fiction", "Spirited Away"):
            cands.extend(svc.search_movies(seed_t, limit=1))
        if not cands:
            cands = svc.list_movies(page=1, page_size=10)["items"]

    if not cands:
        st.warning("No matching movie found.")
        return

    c_labels = {c["movieId"]: c["unique_label"] for c in cands}
    f1, f2, f3, f4 = st.columns([2.2, 1.1, 1.1, 1.0])
    with f1:
        seed_id = st.selectbox("Seed Movie", list(c_labels.keys()), format_func=lambda k: c_labels[k])
    with f2:
        genre_f = st.selectbox("Filter Genre", ["All"] + svc.all_genres, key="rec_g")
    with f3:
        decade_f = st.selectbox("Filter Decade", ["All"] + svc.all_decades, key="rec_d")
    with f4:
        top_n = st.slider("Top-N", 3, 20, 9)

    result = svc.recommend_similar(seed_id, top_n=top_n, model_key=model_key, genre_filter=genre_f, decade_filter=decade_f)
    if not result or not result["recommendations"]:
        st.info("No recommendations found for these filters.")
        return

    st.markdown(
        f"<div class='cm-notice'><strong>Query:</strong> {esc(result['query_movie']['display_title'])} &nbsp;|&nbsp; "
        f"<strong>Model:</strong> <code>{esc(result['model_used'])}</code> &nbsp;|&nbsp; "
        f"{esc(result['score_note'])}</div>",
        unsafe_allow_html=True,
    )
    for row_start in range(0, len(result["recommendations"]), 3):
        cols = st.columns(3)
        for off, rec in enumerate(result["recommendations"][row_start : row_start + 3]):
            rank = row_start + off + 1
            with cols[off]:
                render_movie_card(rec, rank=rank, score_label=result["score_type"].replace("_", " ").title())
                with st.expander("Why this movie?"):
                    st.write(rec["explanation"])
                    if rec.get("shared_terms"):
                        st.caption("Shared terms: " + ", ".join(rec["shared_terms"][:6]))


def render_recommendations() -> None:
    st.markdown(
        "<div class='cm-hero'>"
        "<div class='cm-hero-eyebrow'>Multi-Model Retrieval</div>"
        "<h1 class='cm-hero-title'>Recommendations</h1>"
        "<p class='cm-hero-sub'>Choose a film and a retrieval method. Open an explanation to see what the films share.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    tab_ml, tab_cr = st.tabs([f"MovieLens · {stats['movielens_movies']:,} films", f"TMDB · {stats['tmdb_credits_unique']:,} credits records"])

    with tab_ml:
        render_seed_recommendations()
    with tab_cr:
        st.markdown("#### Cast and crew similarity")
        credit_query = st.text_input("Search TMDB titles", placeholder="Enter a film title or use an ID below")
        st.caption("Try sample verified TMDB IDs: `862` (Toy Story), `11` (Star Wars), `13` (Forrest Gump), `18` (The Fifth Element), `155` (The Dark Knight), `27205` (Inception).")
        col_id, col_k = st.columns([2, 1])
        with col_id:
            if credit_query.strip():
                found = svc.search_credits(credit_query)
                if not found:
                    st.info("No matching titles in the credits index.")
                    return
                labels = {m["tmdb_id"]: f"{m['title']} · TMDB {m['tmdb_id']}" for m in found}
                tmdb_id = st.selectbox("Credits title", list(labels), format_func=labels.get)
            else:
                tmdb_id = st.number_input("TMDB ID", min_value=1, value=862, step=1)
        with col_k:
            cr_top_n = st.slider("Top-N Similar Credits", 3, 15, 6)
        if st.button("Find Similar by Cast & Crew"):
            cr_res = svc.recommend_credits_similar(int(tmdb_id), top_n=cr_top_n)
            if cr_res is None:
                st.warning(f"TMDB ID {tmdb_id} was not found in credits.csv.")
            else:
                qc = cr_res["query_credit"]
                st.success(
                    f"**{qc.get('title') or 'Film'} · TMDB #{qc['tmdb_id']}** — Director(s): {', '.join(qc['directors']) or 'N/A'} | "
                    f"Top Cast: {', '.join(qc['top_cast'][:5]) or 'N/A'}"
                )
                if cr_res["recommendations"]:
                    st.dataframe(cr_res["recommendations"], width="stretch", hide_index=True)
                else:
                    st.info("No indexed collaborators overlap with this title.")


def render_personalized() -> None:
    st.markdown(
        "<div class='cm-hero'>"
        "<div class='cm-hero-eyebrow'>Session Taste Profile</div>"
        "<h1 class='cm-hero-title'>Personalized Picks</h1>"
        "<p class='cm-hero-sub'>Rate a few movies. Scores above 3 shape your recommendations. Every movie you rate stays out of the results.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    if "liked_movies" not in st.session_state:
        st.session_state["liked_movies"] = {}  # {movieId: rating}

    search_add = st.text_input("Search a movie to add to your taste profile", placeholder="e.g. Inception, Interstellar, Toy Story, Fight Club…")
    if search_add.strip():
        hits = svc.search_movies(search_add, limit=6)
        for h in hits:
            c1, c2, c3 = st.columns([3, 1.2, 1])
            with c1:
                st.write(f"**{h['display_title']}** — {', '.join(h['genres'][:3])}")
            with c2:
                rating = st.slider("Rating", 1.0, 5.0, 4.5, 0.5, key=f"prate_{h['movieId']}", label_visibility="collapsed")
            with c3:
                if st.button("Add", key=f"padd_{h['movieId']}", width="stretch"):
                    st.session_state["liked_movies"][h["movieId"]] = rating
                    st.rerun()

    if st.session_state["liked_movies"]:
        st.markdown("#### Your Selected Movies")
        for mid, rval in list(st.session_state["liked_movies"].items()):
            m = svc.get_movie(mid)
            if not m:
                continue
            ca, cb = st.columns([5, 1])
            with ca:
                st.write(f"★ **{rval:.1f}** — {m['display_title']} ({', '.join(m['genres'][:3])})")
            with cb:
                if st.button("Remove", key=f"prm_{mid}"):
                    del st.session_state["liked_movies"][mid]
                    st.rerun()
        if st.button("Clear All Selections"):
            st.session_state["liked_movies"] = {}
            st.rerun()
    else:
        st.info("Your profile is empty. Start with a film you love.")

    pref_genres = st.multiselect("Optional Preferred Genres Filter", svc.all_genres)
    top_n = st.slider("Number of Recommendations", 3, 20, 9, key="pers_n")

    liked_ids = list(st.session_state["liked_movies"].keys())
    res = svc.recommend_personalized(
        liked_movie_ids=liked_ids,
        ratings_map=st.session_state["liked_movies"],
        preferred_genres=pref_genres or None,
        top_n=top_n,
    )
    st.markdown(f"<div class='cm-notice'><strong>Strategy:</strong> <code>{esc(res['strategy'])}</code> — {esc(res['note'])}</div>", unsafe_allow_html=True)
    if not res["recommendations"]:
        st.info("No unseen films match this selection. Try a broader genre filter.")
    for row_start in range(0, len(res["recommendations"]), 3):
        cols = st.columns(3)
        for off, rec in enumerate(res["recommendations"][row_start : row_start + 3]):
            rank = row_start + off + 1
            with cols[off]:
                render_movie_card(rec, rank=rank, score_label="Profile Similarity")
                with st.expander("Why this movie?"):
                    st.write(rec["explanation"])


def render_project_info() -> None:
    st.markdown(
        "<div class='cm-hero'>"
        "<div class='cm-hero-eyebrow'>Academic Documentation & Attribution</div>"
        "<h1 class='cm-hero-title'>Project Information</h1>"
        "<p class='cm-hero-sub'>Architecture, methodology, data sources, known limitations, and reproducibility overview.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"Explore **{stats['movielens_movies']:,} MovieLens titles** and "
        f"**{stats['tmdb_credits_unique']:,} TMDB credit records** from historical snapshots. "
        "Only verified mappings connect MovieLens and TMDB. "
        "The rating counts and averages on movie cards use the model fitting partition."
    )
    st.write("The two dashboards show the dataset, validation choices, test metrics and individual experiment records.")
    st.caption("Posters load from MetaHub and TMDB when available. Data from GroupLens and The Movies Dataset on Kaggle. "
               "This product is not endorsed or certified by TMDB.")
    st.json(svc.selection, expanded=False)
    arch_img = resolve_path("reports/figures/arch_system_architecture.png")
    if arch_img.exists():
        st.image(str(arch_img), caption="Movie Recommender System Architecture", width="stretch")


# ── ROUTE TO ACTIVE PAGE ──────────────────────────────────────────────────────
if page == "Home & Discovery":
    render_home()
elif page == "Movie Details":
    render_movie_details()
elif page == "Recommendations":
    render_recommendations()
elif page == "Personalized Picks":
    render_personalized()
elif page == "Model Performance":
    render_performance_dashboard(svc)
elif page == "Dataset Analysis":
    render_data_dashboard(svc)
elif page == "Project Info":
    render_project_info()

st.markdown(
    "<div class='cm-footer'>"
    "Movie Recommender System &nbsp;·&nbsp; Built with Python, scikit-learn, FastAPI & Streamlit &nbsp;·&nbsp; "
    "Data: GroupLens MovieLens & TMDB (via Kaggle)"
    "</div>",
    unsafe_allow_html=True,
)
