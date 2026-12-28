"""CineMatch FastAPI REST backend wrapping the shared RecommendationService.

Run locally with:
    uvicorn app.backend.main:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.backend.schemas import (
    GenreCount,
    HealthResponse,
    ModelInfo,
    MovieItem,
    PaginatedMoviesResponse,
    PersonalizedRequest,
    PersonalizedResponse,
    SimilarRecommendationsResponse,
)
from src.recommendation.service import RecommendationService
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="CineMatch Movie Recommender API",
    version="2.0.0",
    description=(
        "REST API for CineMatch v2: MovieLens content-based recommendations, "
        "TMDB credits cast/director similarity, personalized profiles, and real benchmark metrics."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501", "http://localhost:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_service() -> RecommendationService:
    return RecommendationService()


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    svc = get_service()
    stats = svc.get_stats()
    return HealthResponse(
        status="ok",
        service="CineMatch API",
        version="2.0.0",
        movielens_movies=stats["movielens_movies"],
        tmdb_credits_unique=stats["tmdb_credits_unique"],
        dataset_mode=stats["dataset_mode"],
    )


@app.get("/stats", tags=["System"])
def get_stats() -> dict[str, Any]:
    return get_service().get_stats()


@app.get("/genres", response_model=list[GenreCount], tags=["Catalog"])
def get_genres() -> list[GenreCount]:
    return [GenreCount(**g) for g in get_service().list_genres()]


@app.get("/movies", response_model=PaginatedMoviesResponse, tags=["Catalog"])
def list_movies(
    genre: str | None = Query(default=None, description="Filter by genre name"),
    decade: str | None = Query(default=None, description="Filter by decade e.g. '1990s'"),
    sort_by: str = Query(default="discovery", pattern="^(discovery|popular|top_rated|newest|oldest|title)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=24, ge=1, le=100),
) -> PaginatedMoviesResponse:
    res = get_service().list_movies(genre=genre, decade=decade, sort_by=sort_by, page=page, page_size=page_size)
    return PaginatedMoviesResponse(**res)


@app.get("/movies/search", response_model=list[MovieItem], tags=["Catalog"])
def search_movies(
    q: str = Query(..., min_length=1, max_length=120, description="Title search query"),
    limit: int = Query(default=20, ge=1, le=50),
) -> list[MovieItem]:
    items = get_service().search_movies(q, limit=limit)
    return [MovieItem(**item) for item in items]


@app.get("/movies/{movie_id}", response_model=MovieItem, tags=["Catalog"])
def get_movie(movie_id: int) -> MovieItem:
    item = get_service().get_movie(movie_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Movie with movieId={movie_id} not found.")
    return MovieItem(**item)


@app.get("/recommendations/{movie_id}", response_model=SimilarRecommendationsResponse, tags=["Recommendations"])
def get_similar_recommendations(
    movie_id: int,
    top_n: int = Query(default=10, ge=1, le=50),
    model: str | None = Query(default=None),
    genre: str | None = Query(default=None),
    decade: str | None = Query(default=None),
) -> SimilarRecommendationsResponse:
    if model is not None and model not in get_service().model_registry and model != "tfidf_lsa":
        raise HTTPException(status_code=422, detail="Unknown model. See /models.")
    res = get_service().recommend_similar(
        movie_id=movie_id, top_n=top_n, model_key=model, genre_filter=genre, decade_filter=decade
    )
    if res is None:
        raise HTTPException(status_code=404, detail=f"Movie with movieId={movie_id} not found.")
    return SimilarRecommendationsResponse(**res)


@app.post("/recommendations/personalized", response_model=PersonalizedResponse, tags=["Recommendations"])
def get_personalized_recommendations(payload: PersonalizedRequest) -> PersonalizedResponse:
    res = get_service().recommend_personalized(
        liked_movie_ids=payload.liked_movie_ids,
        ratings_map=payload.ratings,
        preferred_genres=payload.preferred_genres,
        top_n=payload.top_n,
    )
    return PersonalizedResponse(**res)


@app.get("/credits/search", tags=["TMDB Credits Track"])
def search_credits(q: str = Query(min_length=1, max_length=120),
                   limit: int = Query(default=20, ge=1, le=50)) -> list[dict[str, Any]]:
    return get_service().search_credits(q, limit)


@app.get("/credits/{tmdb_id}/recommendations", tags=["TMDB Credits Track"])
def get_credits_recommendations(
    tmdb_id: int,
    top_n: int = Query(default=10, ge=1, le=50),
) -> dict[str, Any]:
    res = get_service().recommend_credits_similar(tmdb_id=tmdb_id, top_n=top_n)
    if res is None:
        raise HTTPException(status_code=404, detail=f"TMDB credits record tmdb_id={tmdb_id} not found.")
    return res


@app.get("/models", response_model=list[ModelInfo], tags=["Models & Evaluation"])
def list_models() -> list[ModelInfo]:
    return [ModelInfo(**m) for m in get_service().get_models_info()]


@app.get("/models/metrics", tags=["Models & Evaluation"])
def get_model_metrics() -> dict[str, Any]:
    return get_service().get_metrics()
