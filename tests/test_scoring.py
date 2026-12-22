"""Unit tests for geolocation math, scoring normalization, and availability invariants."""

from __future__ import annotations

from matchy.engine import load_providers
from matchy.models import ScoringConfig
from matchy.scoring import (
    compute_distance_score,
    compute_rating_score,
    haversine_km,
    rank_and_filter_providers,
)


def test_haversine_known_distances() -> None:
    # Same point -> 0 km
    assert haversine_km(35.836, 10.596, 35.836, 10.596) == 0.0
    # Sahloul to Monastir (~20-22 km)
    dist = haversine_km(35.836, 10.596, 35.76689, 10.81379)
    assert 19.0 < dist < 23.0


def test_distance_and_rating_monotonicity() -> None:
    assert compute_distance_score(0.0) == 1.0
    assert compute_distance_score(1.0) > compute_distance_score(6.0) > compute_distance_score(20.0) > 0.0
    assert compute_rating_score(5.0) == 1.0
    assert compute_rating_score(4.9) > compute_rating_score(4.0) > compute_rating_score(2.0)


def test_unavailable_provider_never_ranks_first() -> None:
    providers = load_providers()
    # Simulate a Sahloul chauffe-eau query where P03 (disponible=False) matches best semantically.
    llm_scores = {"P01": 0.90, "P02": 0.85, "P03": 1.0, "P04": 0.75}
    embed_scores = {"P01": 0.82, "P02": 0.78, "P03": 0.95, "P04": 0.70}
    lex_scores = {"P01": 0.80, "P02": 0.50, "P03": 0.95, "P04": 0.40}

    ranked, status = rank_and_filter_providers(
        providers=providers,
        client_lat=35.836,
        client_lng=10.596,
        llm_scores=llm_scores,
        embed_scores=embed_scores,
        lexical_scores=lex_scores,
        is_supported_service=True,
        config=ScoringConfig(),
    )

    assert status == "matched"
    assert len(ranked) > 0
    assert ranked[0].disponible is True
    assert ranked[0].id != "P03"
    if any(m.id == "P03" for m in ranked):
        p03_rank = next(m.rank for m in ranked if m.id == "P03")
        assert p03_rank >= 2


def test_only_unavailable_match_returns_no_available_provider() -> None:
    providers = load_providers()
    # Only P03 matches, and P03 has disponible=False -> must NEVER return P03 at #1.
    ranked, status = rank_and_filter_providers(
        providers=providers,
        client_lat=35.836,
        client_lng=10.596,
        llm_scores={"P03": 1.0},
        embed_scores={"P03": 1.0},
        lexical_scores={"P03": 1.0},
        is_supported_service=True,
        config=ScoringConfig(),
    )
    assert status == "no_available_provider"
    assert ranked == []


def test_out_of_scope_returns_empty() -> None:
    providers = load_providers()
    ranked, status = rank_and_filter_providers(
        providers=providers,
        client_lat=35.836,
        client_lng=10.596,
        llm_scores={},
        embed_scores={p.id: 0.2 for p in providers},
        lexical_scores={p.id: 0.0 for p in providers},
        is_supported_service=False,
        config=ScoringConfig(),
    )
    assert status == "no_match"
    assert ranked == []


def test_msaken_distance_beats_khezama_for_plumbing() -> None:
    providers = load_providers()
    llm_scores = {"P01": 0.85, "P02": 0.92, "P04": 0.85}
    embed_scores = {"P01": 0.78, "P02": 0.85, "P04": 0.78}
    lex_scores = {"P01": 0.40, "P02": 0.65, "P04": 0.35}

    ranked, status = rank_and_filter_providers(
        providers=providers,
        client_lat=35.731,
        client_lng=10.581,
        llm_scores=llm_scores,
        embed_scores=embed_scores,
        lexical_scores=lex_scores,
        is_supported_service=True,
        config=ScoringConfig(),
    )
    assert status == "matched"
    assert ranked[0].id == "P04"
