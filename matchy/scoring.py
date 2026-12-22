"""Geolocation math, score normalization, and availability-aware ranking."""

from __future__ import annotations

import math

from matchy.models import Provider, ProviderMatch, ScoreBreakdown, ScoringConfig

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    # Clamp to [0, 1] to guard against floating-point precision overshoot near antipodes.
    a = min(1.0, max(0.0, a))
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return EARTH_RADIUS_KM * c


def compute_distance_score(distance_km: float, scale_km: float = 6.0) -> float:
    """Transform distance (km) into a smooth decay score in (0, 1].

    Using 1 / (1 + d / d0) with d0=6 km gives:
    - 0 km -> 1.00
    - 1.5 km -> 0.80 (local neighborhood difference)
    - 6 km -> 0.50
    - 13 km -> 0.32 (e.g. Msaken vs Khezama)
    - 21 km -> 0.22 (e.g. Sousse vs Monastir, keeping non-zero differentiation)
    """
    return 1.0 / (1.0 + max(0.0, distance_km) / scale_km)


def compute_rating_score(note: float) -> float:
    """Normalize a 0-5 rating onto [0, 1] with quadratic emphasis near the top.

    Because provider ratings cluster tightly between 4.0 and 4.9, squaring
    creates a clearer separation (4.0 -> 0.64 vs 4.9 -> 0.96) than linear note/5.
    """
    clamped = min(5.0, max(0.0, note))
    return (clamped / 5.0) ** 2


def combine_semantic_score(
    llm_score: float | None,
    embed_score: float,
    lexical_score: float,
) -> float:
    """Blend LLM intent/specialty score with embedding and lexical signals.

    When an LLM relevance score is available:
    - An explicit 0.0 (out-of-scope or wrong sub-specialty) vetoes the candidate.
    - Otherwise, we fuse LLM understanding (0.70), dense embeddings (0.25),
      and lexical/Arabizi signal (0.05) into a continuous score in [0, 1].
    When running offline without LLM, we rely on dense embeddings + lexical match.
    """
    embed_clamped = min(1.0, max(0.0, embed_score))
    lexical_clamped = min(1.0, max(0.0, lexical_score))

    if llm_score is not None:
        llm_clamped = min(1.0, max(0.0, llm_score))
        if llm_clamped <= 0.0:
            return 0.0
        return min(
            1.0,
            0.70 * llm_clamped + 0.25 * embed_clamped + 0.05 * lexical_clamped,
        )

    return min(1.0, 0.80 * embed_clamped + 0.20 * lexical_clamped)


def rank_and_filter_providers(
    providers: list[Provider],
    client_lat: float,
    client_lng: float,
    llm_scores: dict[str, float] | None,
    embed_scores: dict[str, float],
    lexical_scores: dict[str, float],
    is_supported_service: bool,
    config: ScoringConfig,
) -> tuple[list[ProviderMatch], str]:
    """Filter irrelevant providers, compute composite scores, and enforce availability.

    Hard invariants:
    1. If `is_supported_service` is False or no provider passes `min_semantic_threshold`,
       return an empty list with status "no_match".
    2. An unavailable provider (`disponible == False`) NEVER appears at rank #1.
    3. If relevant providers exist but none are available, return an empty list with
       status "no_available_provider" so an unavailable provider is never pushed to #1.
    """
    if not is_supported_service:
        return [], "no_match"

    available_candidates: list[ProviderMatch] = []
    unavailable_candidates: list[ProviderMatch] = []
    threshold = (
        config.min_semantic_threshold
        if llm_scores is not None
        else config.offline_semantic_threshold
    )

    for provider in providers:
        dist_km = haversine_km(client_lat, client_lng, provider.lat, provider.lng)
        if config.max_distance_km is not None and dist_km > config.max_distance_km:
            continue

        llm_sem = llm_scores.get(provider.id, 0.0) if llm_scores is not None else None
        emb_sem = embed_scores.get(provider.id, 0.0)
        lex_sem = lexical_scores.get(provider.id, 0.0)

        sem_score = combine_semantic_score(llm_sem, emb_sem, lex_sem)
        if sem_score < threshold:
            continue

        dist_score = compute_distance_score(dist_km, config.distance_scale_km)
        note_score = compute_rating_score(provider.note)

        base_score = (
            config.weight_semantic * sem_score
            + config.weight_distance * dist_score
            + config.weight_rating * note_score
        )
        avail_mult = 1.0 if provider.disponible else config.unavailable_penalty
        final_score = base_score * avail_mult

        candidate = ProviderMatch(
            rank=0,
            id=provider.id,
            categorie=provider.categorie,
            description=provider.description,
            quartier=provider.quartier,
            lat=provider.lat,
            lng=provider.lng,
            note=provider.note,
            disponible=provider.disponible,
            distance_km=round(dist_km, 2),
            score=round(final_score, 4),
            breakdown=ScoreBreakdown(
                semantic=round(sem_score, 4),
                distance=round(dist_score, 4),
                rating=round(note_score, 4),
                availability_multiplier=avail_mult,
                llm_semantic=round(llm_sem, 4) if llm_sem is not None else None,
                embedding_semantic=round(emb_sem, 4),
                lexical_semantic=round(lex_sem, 4),
            ),
        )

        if provider.disponible:
            available_candidates.append(candidate)
        else:
            unavailable_candidates.append(candidate)

    if not available_candidates and not unavailable_candidates:
        return [], "no_match"

    if not available_candidates:
        # Strict A2 rule: never place an unavailable provider in position #1.
        return [], "no_available_provider"

    available_candidates.sort(key=lambda item: (-item.score, item.distance_km, -item.note))
    unavailable_candidates.sort(key=lambda item: (-item.score, item.distance_km, -item.note))

    ordered = list(available_candidates)
    if config.include_unavailable_in_results:
        ordered.extend(unavailable_candidates)

    top_matches = ordered[: config.top_k]
    for idx, match_item in enumerate(top_matches, start=1):
        match_item.rank = idx

    return top_matches, "matched"
