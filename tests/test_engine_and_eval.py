"""Integration tests for MatchingEngine, FastAPI endpoints, and evaluate.py."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from api import app, get_engine
from evaluate import evaluate_csv, normalize_expected_label
from matchy.engine import MatchingEngine
from matchy.llm import GeminiLLMClient
from matchy.models import ProviderMatch, QueryIntent, TokenUsage


class _StubLLMClient(GeminiLLMClient):
    """Deterministic stub simulating Gemini responses without network calls."""

    def __init__(self) -> None:
        super().__init__(api_key="", model="stub-gemini")

    @property
    def is_available(self) -> bool:
        return True

    def analyze_query(self, raw_query: str, providers, usage: TokenUsage) -> QueryIntent:
        q = raw_query.lower()
        usage.add(200, 50, 12.0, model="stub-gemini")
        if "vétérinaire" in q:
            return QueryIntent(
                raw_query=raw_query,
                detected_language="fr",
                intent_fr="vétérinaire pour animal",
                is_supported_service=False,
                matched_categories=[],
                provider_relevance={},
                used_llm=True,
            )
        if "n7awel" in q:
            return QueryIntent(
                raw_query=raw_query,
                detected_language="darija",
                intent_fr="déménagement et transport de meubles",
                is_supported_service=True,
                matched_categories=["Déménagement"],
                provider_relevance={"P25": 0.96},
                used_llm=True,
            )
        return QueryIntent(
            raw_query=raw_query,
            detected_language="fr",
            intent_fr="plomberie fuite eau robinet",
            is_supported_service=True,
            matched_categories=["Plomberie"],
            provider_relevance={"P01": 0.88, "P02": 0.94, "P03": 0.90, "P04": 0.86},
            used_llm=True,
        )

    def generate_explanations(
        self,
        raw_query: str,
        intent_fr: str,
        matches: list[ProviderMatch],
        usage: TokenUsage,
        known_quartiers: set[str] | None = None,
    ) -> list[ProviderMatch]:
        usage.add(180, 40, 10.0, model="stub-gemini")
        for item in matches:
            dist_fr = f"{item.distance_km:.1f}".replace(".", ",")
            note_fr = f"{item.note:.1f}".replace(".", ",")
            item.explication = f"Situé à {item.quartier} ({dist_fr} km), {item.description}, noté {note_fr}/5."
            item.explanation_validated = True
        return matches


def test_engine_end_to_end_with_stub_llm() -> None:
    engine = MatchingEngine(llm_client=_StubLLMClient())
    resp = engine.match("n7awel dar jdida", 35.79, 10.63)
    assert resp.status == "matched"
    assert resp.matches[0].id == "P25"
    assert resp.matches[0].explication is not None

    vet = engine.match("Je cherche un vétérinaire", 35.846, 10.606)
    assert vet.status == "no_match"
    assert vet.matches == []


def test_offline_degraded_mode_rejects_out_of_scope_and_handles_valid_queries(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_BACKEND", "tfidf")
    engine = MatchingEngine()

    for query in [
        "il me faut un dentiste",
        "pouvez-vous me trouver un avocat",
        "mon chien est malade besoin un vétérinaire",
        "Je suis bloqué dehors, j'ai perdu mes clés",
    ]:
        resp = engine.match(query, 35.836, 10.596, explain=False)
        assert resp.used_llm is False
        assert resp.degraded_mode is True
        assert resp.status == "offline_uncertain", f"Unexpected status for {query}: {resp.matches}"
        assert "impossible d'interpréter" in resp.message.lower()
        assert resp.matches == []

    typo_plombier = engine.match("plonbier", 35.836, 10.596, explain=False)
    assert typo_plombier.status == "matched"
    assert typo_plombier.matches[0].categorie == "Plomberie"

    elec = engine.match("coupure de courant dans toute la maison", 35.870, 10.535, explain=False)
    assert elec.status == "matched"
    assert elec.matches[0].id == "P06"

    cuisine = engine.match("il y a de l'eau partout dans ma cuisine", 35.836, 10.596, explain=False)
    assert cuisine.status == "matched"
    assert cuisine.matches[0].id == "P01"


def test_token_usage_counts_thinking_tokens() -> None:
    usage = TokenUsage()
    usage.add(100, 40, 200.0, model="gemini-3.5-flash", thoughts_tokens=60)
    assert usage.thoughts_tokens == 60
    assert usage.total_tokens == 200


def test_offline_fallback_works_on_requests_csv(monkeypatch) -> None:
    # Verify pure TF-IDF fallback achieves >= 8/10 without external API calls.
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_BACKEND", "tfidf")
    summary_tfidf = evaluate_csv("requests.csv", explain=False)
    assert summary_tfidf["total"] == 10
    assert summary_tfidf["top1_hits"] >= 8


def test_local_embeddings_offline_on_requests_csv(monkeypatch) -> None:
    pytest.importorskip("sentence_transformers")
    # Verify local multilingual-e5-small embeddings achieve >= 9/10 without LLM.
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_BACKEND", "local")
    summary_local = evaluate_csv("requests.csv", explain=False)
    assert summary_local["total"] == 10
    assert summary_local["top1_hits"] >= 9


def test_normalize_expected_label() -> None:
    assert normalize_expected_label("AUCUN") == "AUCUN"
    assert normalize_expected_label(" none ") == "AUCUN"
    assert normalize_expected_label("") == "AUCUN"
    assert normalize_expected_label("P04") == "P04"


def test_fastapi_endpoints(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    get_engine.cache_clear()
    client = TestClient(app)

    ui = client.get("/")
    assert ui.status_code == 200
    assert "Carte géographique Sousse" in ui.text
    assert "buildRadarSvg" in ui.text

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["providers_count"] == 28

    providers = client.get("/providers")
    assert providers.status_code == 200
    assert len(providers.json()) == 28

    res = client.post(
        "/match",
        json={"texte": "fuite d'eau sous l'évier", "lat": 35.846, "lng": 10.606, "explain": True},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "matched"
    assert len(data["matches"]) >= 1
