"""Data models and configuration schemas for the Matchy+ matching engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field


class Provider(BaseModel):
    """Represents a service provider loaded from providers.json."""

    id: str
    categorie: str
    description: str
    quartier: str
    lat: float
    lng: float
    note: float = Field(ge=0.0, le=5.0)
    disponible: bool

    def profile_text(self) -> str:
        """Return the canonical searchable text combining category and description."""
        return f"{self.categorie} : {self.description}"


@dataclass(frozen=True)
class ScoringConfig:
    """Tunable hyperparameters controlling relevance gating and ranking weights.

    All weights sum to 1.0 for transparent linear combination after semantic gating.
    Keeping these constants centralized allows instant tuning during live reviews.
    """

    weight_semantic: float = 0.55
    weight_distance: float = 0.30
    weight_rating: float = 0.15
    distance_scale_km: float = 6.0
    min_semantic_threshold: float = 0.45
    offline_semantic_threshold: float = 0.54
    max_distance_km: float | None = None
    include_unavailable_in_results: bool = True
    unavailable_penalty: float = 0.40
    top_k: int = 5

    def __post_init__(self) -> None:
        total = self.weight_semantic + self.weight_distance + self.weight_rating
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total:.4f}")
        if self.distance_scale_km <= 0:
            raise ValueError("distance_scale_km must be positive")
        if not 0.0 <= self.min_semantic_threshold <= 1.0:
            raise ValueError("min_semantic_threshold must be between 0 and 1")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")


@dataclass
class TokenUsage:
    """Tracks cumulative LLM API token usage (including thinking tokens) and latency."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    calls: int = 0
    model: str = ""

    def add(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        model: str = "",
        thoughts_tokens: int = 0,
        api_total_tokens: int = 0,
    ) -> None:
        """Accumulate usage metrics from one LLM call."""
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.thoughts_tokens += thoughts_tokens
        computed = prompt_tokens + completion_tokens + thoughts_tokens
        self.total_tokens += api_total_tokens if api_total_tokens > 0 else computed
        self.latency_ms += latency_ms
        self.calls += 1
        if model:
            self.model = model

    def to_dict(self) -> dict[str, object]:
        """Serialize usage statistics for JSON/API responses."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "thoughts_tokens": self.thoughts_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": round(self.latency_ms, 1),
            "calls": self.calls,
            "model": self.model,
        }


@dataclass
class QueryIntent:
    """Structured semantic interpretation produced by Part A query understanding."""

    raw_query: str
    detected_language: str
    intent_fr: str
    is_supported_service: bool
    matched_categories: list[str] = field(default_factory=list)
    provider_relevance: dict[str, float] = field(default_factory=dict)
    reason: str = ""
    used_llm: bool = True


class ScoreBreakdown(BaseModel):
    """Detailed sub-scores explaining why a provider received its final score."""

    semantic: float = Field(ge=0.0, le=1.0)
    distance: float = Field(ge=0.0, le=1.0)
    rating: float = Field(ge=0.0, le=1.0)
    availability_multiplier: float = Field(ge=0.0, le=1.0)
    llm_semantic: float | None = None
    embedding_semantic: float = Field(ge=0.0, le=1.0)
    lexical_semantic: float = Field(ge=0.0, le=1.0)


class ProviderMatch(BaseModel):
    """A single ranked provider candidate returned by match()."""

    rank: int
    id: str
    categorie: str
    description: str
    quartier: str
    lat: float
    lng: float
    note: float
    disponible: bool
    distance_km: float
    score: float
    breakdown: ScoreBreakdown
    explication: str | None = None
    explanation_validated: bool = True


class MatchResponse(BaseModel):
    """Full structured result of match(texte, lat, lng)."""

    query: str
    client_lat: float
    client_lng: float
    status: Literal["matched", "no_match", "no_available_provider", "offline_uncertain"]
    message: str
    detected_language: str
    intent_fr: str
    used_llm: bool = True
    degraded_mode: bool = False
    matches: list[ProviderMatch]
    usage: dict[str, object]
