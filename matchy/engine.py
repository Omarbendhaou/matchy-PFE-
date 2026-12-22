"""Core matching orchestrator exposing match(texte, lat, lng) and MatchingEngine."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from matchy.embeddings import EmbeddingMatcher
from matchy.llm import GeminiLLMClient
from matchy.models import MatchResponse, Provider, ScoringConfig, TokenUsage
from matchy.preprocessor import LexicalMatcher
from matchy.scoring import rank_and_filter_providers

load_dotenv()

DEFAULT_PROVIDERS_PATH = Path(__file__).resolve().parent.parent / "providers.json"


def load_providers(path: str | Path = DEFAULT_PROVIDERS_PATH) -> list[Provider]:
    """Load and validate provider records from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Provider.model_validate(item) for item in raw]


class MatchingEngine:
    """End-to-end Matchy+ engine combining LLM understanding, embeddings, geolocation, and Part B explanations."""

    def __init__(
        self,
        providers_path: str | Path = DEFAULT_PROVIDERS_PATH,
        config: ScoringConfig | None = None,
        llm_client: GeminiLLMClient | None = None,
        embedding_matcher: EmbeddingMatcher | None = None,
    ) -> None:
        self.providers_path = Path(providers_path)
        self.providers = load_providers(self.providers_path)
        self.config = config or ScoringConfig()
        self.llm = llm_client or GeminiLLMClient()
        self.embeddings = embedding_matcher or EmbeddingMatcher(self.providers)
        self.lexical = LexicalMatcher(self.providers)

    def _select_candidates_for_llm(self, texte: str) -> list[Provider]:
        """Return all providers when catalog is small (<= 60), or top-25 embedding candidates at scale."""
        if len(self.providers) <= 60:
            return self.providers

        # Large-catalog path (> 60 providers): pre-filter via dense embeddings + lexical scores.
        emb_scores = self.embeddings.score_all(texte)
        lex_scores = self.lexical.score_all(texte)
        scored = sorted(
            self.providers,
            key=lambda p: -(0.6 * emb_scores.get(p.id, 0.0) + 0.4 * lex_scores.get(p.id, 0.0)),
        )
        return scored[:25]

    def match(
        self,
        texte: str,
        lat: float,
        lng: float,
        explain: bool = True,
        config_override: ScoringConfig | None = None,
    ) -> MatchResponse:
        """Find and explain the top matching providers for a client request and GPS location."""
        cfg = config_override or self.config
        usage = TokenUsage(model=self.llm.model)

        cleaned_query = (texte or "").strip()
        if not cleaned_query:
            return MatchResponse(
                query=texte,
                client_lat=lat,
                client_lng=lng,
                status="no_match",
                message="Veuillez décrire votre besoin afin que nous puissions vous proposer un prestataire.",
                detected_language="unknown",
                intent_fr="",
                matches=[],
                usage=usage.to_dict(),
            )

        # Part A — Step 1: Semantic interpretation (handles Darija, typos, implicit needs, out-of-scope)
        llm_candidates = self._select_candidates_for_llm(cleaned_query)
        intent = self.llm.analyze_query(cleaned_query, llm_candidates, usage=usage)

        # Part A — Step 2: Dense embeddings + lexical signals computed over clean French intent
        embed_scores = self.embeddings.score_all(intent.intent_fr)
        lex_scores = self.lexical.score_all(f"{cleaned_query} {intent.intent_fr}")
        llm_scores = intent.provider_relevance if intent.used_llm else None

        # Part A — Step 3: Multi-factor scoring, distance decay, semantic threshold, availability invariant
        ranked, status = rank_and_filter_providers(
            providers=self.providers,
            client_lat=lat,
            client_lng=lng,
            llm_scores=llm_scores,
            embed_scores=embed_scores,
            lexical_scores=lex_scores,
            is_supported_service=intent.is_supported_service,
            config=cfg,
        )

        # Part B — Grounded 1-sentence French explanations
        if explain and ranked:
            known_quartiers = {p.quartier for p in self.providers}
            ranked = self.llm.generate_explanations(
                raw_query=cleaned_query,
                intent_fr=intent.intent_fr,
                matches=ranked,
                usage=usage,
                known_quartiers=known_quartiers,
            )

        degraded = not intent.used_llm
        if status == "matched":
            message = f"{len(ranked)} prestataire(s) pertinent(s) trouvé(s)."
            if degraded:
                message = f"[Mode dégradé hors-ligne : LLM indisponible] {message}"
        elif status == "no_available_provider":
            message = (
                "Des prestataires correspondent à votre demande, mais aucun n'est actuellement disponible."
            )
            if degraded:
                message = f"[Mode dégradé hors-ligne : LLM indisponible] {message}"
        elif degraded:
            status = "offline_uncertain"
            message = (
                "Mode hors-ligne (LLM indisponible) : impossible d'interpréter cette demande "
                "avec certitude sans le modèle LLM."
            )
        else:
            message = (
                "Aucun prestataire de notre catalogue ne convient à cette demande."
            )

        return MatchResponse(
            query=texte,
            client_lat=lat,
            client_lng=lng,
            status=status,
            message=message,
            detected_language=intent.detected_language,
            intent_fr=intent.intent_fr,
            used_llm=intent.used_llm,
            degraded_mode=degraded,
            matches=ranked,
            usage=usage.to_dict(),
        )


@lru_cache(maxsize=2)
def _get_default_engine(providers_path: str) -> MatchingEngine:
    return MatchingEngine(providers_path=providers_path)


def match(
    texte: str,
    lat: float,
    lng: float,
    explain: bool = True,
    providers_path: str | Path = DEFAULT_PROVIDERS_PATH,
    top_k: int | None = None,
) -> dict[str, object]:
    """Top-level required API matching a request (texte, lat, lng) to top-5 providers.

    Returns a clean JSON-serializable dict containing status, message, intent,
    ranked providers (with score, distance_km, explication), and LLM usage metrics.
    """
    engine = _get_default_engine(str(Path(providers_path).resolve()))
    override = None
    if top_k is not None and top_k != engine.config.top_k:
        override = ScoringConfig(
            weight_semantic=engine.config.weight_semantic,
            weight_distance=engine.config.weight_distance,
            weight_rating=engine.config.weight_rating,
            distance_scale_km=engine.config.distance_scale_km,
            min_semantic_threshold=engine.config.min_semantic_threshold,
            max_distance_km=engine.config.max_distance_km,
            include_unavailable_in_results=engine.config.include_unavailable_in_results,
            unavailable_penalty=engine.config.unavailable_penalty,
            top_k=top_k,
        )
    return engine.match(texte, lat, lng, explain=explain, config_override=override).model_dump()
