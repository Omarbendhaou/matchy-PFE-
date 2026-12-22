"""Unit tests for Part B anti-hallucination validators and hybrid factual assembly."""

from __future__ import annotations

from matchy.llm import (
    assemble_explanation,
    build_fallback_explanation,
    validate_explanation,
    validate_specialty_clause,
)
from matchy.models import ProviderMatch, ScoreBreakdown


def _make_match(
    pid: str = "P02",
    description: str = "Installation sanitaire, fuites, robinetterie, WC",
    distance_km: float = 1.4,
    note: float = 4.9,
    disponible: bool = True,
) -> ProviderMatch:
    return ProviderMatch(
        rank=1,
        id=pid,
        categorie="Plomberie",
        description=description,
        quartier="Khezama",
        lat=35.84855,
        lng=10.60579,
        note=note,
        disponible=disponible,
        distance_km=distance_km,
        score=0.91,
        breakdown=ScoreBreakdown(
            semantic=0.95,
            distance=0.83,
            rating=0.96,
            availability_multiplier=1.0 if disponible else 0.4,
            llm_semantic=0.95,
            embedding_semantic=0.90,
            lexical_semantic=0.70,
        ),
    )


def test_valid_grounded_explanation_and_assembly() -> None:
    m = _make_match(distance_km=1.2, note=4.9)
    clause = "spécialiste des fuites et de la robinetterie"
    ok_clause, reason_clause = validate_specialty_clause(clause, m)
    assert ok_clause, reason_clause

    sentence = assemble_explanation(clause, m)
    assert sentence == "Proche de chez vous (1,2 km), spécialiste des fuites et de la robinetterie, noté 4,9/5."
    ok, reason = validate_explanation(sentence, m, known_quartiers={"Khezama", "Sahloul"})
    assert ok, reason


def test_catches_swapped_distance_as_rating_and_ungrounded_claims() -> None:
    m = _make_match(distance_km=1.4, note=4.9)
    for bad in [
        "Proche de chez vous (1,4 km), spécialiste des fuites, noté 1,4/5.",
        "Proche de chez vous (1,4 km), disponible ce soir même, noté 4,9/5.",
        "Proche de chez vous (1,4 km), très apprécié de ses clients, noté 4,9/5.",
        "Plombier à 1,4 km avec tarif dès 40 DT, noté 4,9/5.",
        "Proche de chez vous (1,4 km), arrive en 20 minutes, noté 4,9/5.",
        "Plombier avec 12 ans d'expérience à 1,4 km, noté 4,9/5.",
        "Proche de chez vous (1,4 km), disponible 24/7 pour vos fuites, noté 4,9/5.",
        "Situé à 8,5 km de chez vous, spécialiste des fuites, noté 4,9/5.",
        "Proche de chez vous (1,4 km). Il intervient sur les fuites. Noté 4,9/5.",
    ]:
        ok, _ = validate_explanation(bad, m)
        assert not ok, f"Should have rejected hallucinated text: {bad}"


def test_specialty_clause_validator_rejects_ungrounded_phrases() -> None:
    m = _make_match(distance_km=1.4, note=4.9)
    for bad_clause in [
        "disponible ce soir même",
        "très apprécié de ses clients",
        "spécialiste de la pose de carrelage",
        "plombier pour fuites et installation gaz",
        "noté 4,9/5 pour vos fuites",
        "intervention rapide en 15 minutes",
        "plombier urgence 24/7",
    ]:
        ok, _ = validate_specialty_clause(bad_clause, m)
        assert not ok, f"Should have rejected ungrounded clause: {bad_clause}"


def test_catches_ungrounded_short_words_like_gaz() -> None:
    p02 = _make_match(
        pid="P02",
        description="Installation sanitaire, fuites, robinetterie, WC",
    )
    ok_bad, reason = validate_specialty_clause("plombier pour fuites et installation gaz", p02)
    assert not ok_bad
    assert "ungrounded_word:gaz" in reason

    p03 = _make_match(
        pid="P03",
        description="Plombier urgence 24/7, chauffe-eau gaz",
        disponible=False,
    )
    ok_good, reason_good = validate_specialty_clause("plombier pour chauffe-eau gaz", p03)
    assert ok_good, reason_good


def test_allows_24_7_only_when_in_description() -> None:
    p03 = _make_match(
        pid="P03",
        description="Plombier urgence 24/7, chauffe-eau gaz",
        distance_km=0.1,
        note=4.7,
        disponible=False,
    )
    clause = "plombier urgence 24/7 pour chauffe-eau gaz"
    ok_c, reason_c = validate_specialty_clause(clause, p03)
    assert ok_c, reason_c
    sentence = assemble_explanation(clause, p03)
    ok, reason = validate_explanation(sentence, p03)
    assert ok, reason


def test_unavailable_provider_must_mention_unavailability() -> None:
    p03 = _make_match(
        pid="P03",
        description="Plombier urgence 24/7, chauffe-eau gaz",
        distance_km=0.1,
        note=4.7,
        disponible=False,
    )
    ok, _ = validate_explanation(
        "Proche de chez vous (0,1 km), spécialiste chauffe-eau gaz, noté 4,7/5.",
        p03,
    )
    assert not ok


def test_fallback_explanation_always_passes_validator() -> None:
    for avail in (True, False):
        m = _make_match(disponible=avail)
        text = build_fallback_explanation(m)
        ok, reason = validate_explanation(text, m, known_quartiers={"Khezama", "Sahloul", "Msaken"})
        assert ok, reason


def test_catches_hallucinated_wrong_quartier() -> None:
    m = _make_match()
    ok, reason = validate_explanation(
        "Situé à Sahloul (1,4 km), spécialiste des fuites, noté 4,9/5.",
        m,
        known_quartiers={"Khezama", "Sahloul", "Msaken"},
    )
    assert not ok
    assert "wrong_quartier" in reason
