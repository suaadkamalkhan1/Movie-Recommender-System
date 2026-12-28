"""Pydantic request and response schemas for CineMatch REST API."""

from __future__ import annotations

from typing import Any, Annotated

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    movielens_movies: int
    tmdb_credits_unique: int
    dataset_mode: str


class MovieItem(BaseModel):
    movieId: int
    title_raw: str
    title_clean: str
    display_title: str
    unique_label: str
    release_year: int | None = None
    decade: str
    genres: list[str]
    primary_genre: str
    genre_count: int
    has_duplicate_title: bool
    poster_url: str | None = None
    poster_fallback: str | None = None
    tmdb_id: int | None = None
    overview: str | None = None
    original_language: str | None = None
    runtime: int | None = None
    top_cast: list[str] = Field(default_factory=list)
    directors: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    rating_count: int = 0
    rating_mean: float | None = None
    ranking_score: float | None = None
    similarity_score: float | None = None
    explanation: str | None = None
    shared_terms: list[str] | None = None


class PaginatedMoviesResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[MovieItem]


class GenreCount(BaseModel):
    genre: str
    count: int


class SimilarRecommendationsResponse(BaseModel):
    query_movie: MovieItem
    model_used: str
    score_type: str
    score_note: str
    recommendations: list[MovieItem]


class PersonalizedRequest(BaseModel):
    liked_movie_ids: list[int] = Field(default_factory=list, description="MovieLens movieId list")
    ratings: dict[int, Annotated[float, Field(ge=0.5, le=5)]] | None = Field(default=None, description="Optional {movieId: rating} weights (0.5-5.0)")
    preferred_genres: list[str] | None = Field(default=None, description="Optional genre filter list")
    top_n: int = Field(default=10, ge=1, le=50)


class PersonalizedResponse(BaseModel):
    strategy: str
    profile_movie_count: int
    note: str
    recommendations: list[MovieItem]


class ModelInfo(BaseModel):
    model_key: str
    display_name: str
    description: str
    is_selected: bool


class GenericDictResponse(BaseModel):
    data: dict[str, Any]
