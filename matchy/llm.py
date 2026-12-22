"""Gemini LLM integration for Part A semantic understanding and Part B grounded explanations.

Key design highlights:
1. Part A uses Gemini for linguistic understanding (Darija Arabizi, Arabic script,
   typos, implicit requests, out-of-scope detection) — blind to distance, rating,
   and availability, with a general prompt (no test-case leakage).
2. Part B uses a hybrid factual design:
   - All numeric/factual elements (distance_km, quartier, note, availability) are
     assembled deterministically in Python so they can never be swapped or invented.
   - Gemini produces only a short French specialty clause from (categorie, description).
   - A strict post-generation validator checks wording, forbidden claims, numbers,
     and lexical grounding against the provider's actual profile, with deterministic
     fallback and full telemetry on LLM vs template-fallback counts.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Iterable

from pydantic import BaseModel, Field

from matchy.models import Provider, ProviderMatch, QueryIntent, TokenUsage
from matchy.preprocessor import expand_preserving_accents, strip_accents

# ---------------------------------------------------------------------------
# Exact prompts (documented verbatim in README for B2 transparency)
# ---------------------------------------------------------------------------

INTENT_SYSTEM_PROMPT = """Tu es le module de compréhension sémantique de Matchy+ (plateforme de services en Tunisie, région de Sousse).
Ton rôle est d'analyser une demande client écrite en français, en darija tunisien (en lettres latines / Arabizi où 2=ء, 3=ع, 5=خ, 7=ح, 8=غ, 9=ق, ou en écriture arabe), avec des fautes d'orthographe, en mélange français/darija, ou de manière implicite sans nommer le métier.

Vocabulaire général de darija tunisienne courante :
- sabbek / blombi (plomberie, eau), trisien / dhaw / STEG (électricité), klimatizeur / s5ana / split (climatisation), nejjar / lou7 / chobbek (menuiserie bois ou alu), sabba8 / sbegha / dhen / rtoba (peinture, façades, étanchéité), menaj / tandhif / zarbia (ménage, tapis), karhba / 3ajla / batri / mikanisien (mécanique auto), mefte7 / beb / 9fel (serrurerie), n7awel / kamyoun (déménagement), 7ajema / 3ers / mosawer (coiffure à domicile, mariage, photo), jarda / 7chich (jardinage), ghassela / frijider / fournou (électroménager), 9raya / sghar (cours particuliers, garde d'enfants), telifoun / pc / wifi (informatique), ysala7 / tasli7 (réparer).

On te fournit uniquement la liste des prestataires du catalogue (id, categorie, description), SANS leurs notes, distances ni disponibilités.

Règles strictes :
1. Traduis/reformule le besoin réel en français simple dans `intent_fr` (en retirant les noms de quartiers ou villes).
2. Détermine `is_supported_service` :
   - `true` UNIQUEMENT si le besoin demandé correspond réellement aux compétences d'au moins un prestataire du catalogue.
   - `false` si aucun prestataire du catalogue ne convient (métier absent du catalogue comme un vétérinaire, spécialité ou matière non proposée, objet hors domaine, ou texte sans demande de service). Ne force jamais une catégorie approximative.
3. Pour `provider_scores`, inclus tous les prestataires du métier pertinent avec un score entre 0.1 et 1.0 selon leur `categorie` ET `description` :
   - 0.90 à 1.00 : correspondance directe avec la spécialité décrite.
   - 0.75 à 0.89 : même métier général capable d'intervenir (ex. autre plombier ou électricien du catalogue même si le mot exact diffère dans sa description), afin que la proximité géographique départage.
   - 0.0 (ou omission) : uniquement si le métier ne convient pas ou pour une discipline incompatible au sein d'une catégorie (ex. maths vs langues, bois vs aluminium)."""

EXPLANATION_SYSTEM_PROMPT = """Tu es l'assistant rédactionnel de Matchy+.
Pour chaque prestataire JSON fourni (`id`, `categorie`, `description`), rédige UNIQUEMENT un court groupe nominal en français (`specialite_fr`, 3 à 10 mots, commençant par une minuscule, sans point final) décrivant sa spécialité pertinente pour la demande.

RÈGLES STRICTES :
- Exemples de format attendu :
  * "spécialiste des fuites et de la robinetterie"
  * "plombier pour canalisations et dégât des eaux"
  * "adapté pour la réparation de climatiseurs"
- Base-toi UNIQUEMENT sur `categorie` et `description` du prestataire.
- INTERDICTIONS ABSOLUES :
  * Aucun chiffre ou nombre (sauf "24/7" si présent littéralement dans `description`).
  * Aucune mention de distance, quartier, note, prix, tarif, avis clients, qualité subjective ("apprécié", "meilleur", "fiable", "expérimenté"), délai ("rapide", "ce soir", "immédiat"), disponibilité ("disponible") ou nom propre."""


# ---------------------------------------------------------------------------
# Structured output schemas for Gemini JSON mode
# ---------------------------------------------------------------------------

class _LLMProviderScore(BaseModel):
    id: str
    score: float = Field(ge=0.0, le=1.0)


class _LLMIntentPayload(BaseModel):
    detected_language: str
    intent_fr: str
    is_supported_service: bool
    matched_categories: list[str] = Field(default_factory=list)
    provider_scores: list[_LLMProviderScore] = Field(default_factory=list)
    reason: str = ""


class _LLMSpecialtyItem(BaseModel):
    id: str
    specialite_fr: str


class _LLMSpecialtiesPayload(BaseModel):
    specialties: list[_LLMSpecialtyItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Anti-hallucination validators & factual assembly
# ---------------------------------------------------------------------------

_FORBIDDEN_CLAIM_PATTERNS = [
    re.compile(r"\b(dt|tnd|dinars?|euros?|gratuit|abordable|tarif|prix|devis|remise)\b", re.IGNORECASE),
    re.compile(r"[€$]"),
    re.compile(
        r"\b(minutes?|heures?|ans?\b|d['’]exp|exp[ée]rience|exp[ée]riment[ée]s?|"
        r"garanti[es]?|certifi[ée]s?|dipl[ôo]m[ée]s?|qualifi[ée]s?|"
        r"imm[ée]diat(?:e|ement)?|rapide(?:ment)?|vite)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(ce\s+soir|aujourd['’]hui|demain|maintenant|tout\s+de\s+suite|week[- ]?end|"
        r"semaine|matin|midi|nuit|libre|ouvert|pr[êe]t)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(appr[ée]ci[ée]s?|clients?|avis|[ée]toiles?|recommand[ée]s?|meilleurs?|"
        r"excellents?|super|fiables?|s[ée]rieux|comp[ée]tents?|efficaces?|sympathiques?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(monsieur|madame|m\.|mme|soci[ée]t[ée]|entreprise)\b", re.IGNORECASE),
]

_NEUTRAL_PHRASE_WORDS = {
    "specialiste",
    "specialise",
    "specialisee",
    "adapte",
    "adaptee",
    "expert",
    "experte",
    "propose",
    "pour",
    "dans",
    "avec",
    "sans",
    "chez",
    "vous",
    "votre",
    "intervention",
    "travaux",
    "service",
    "services",
    "domicile",
    "probleme",
    "problemes",
    "besoin",
    "tous",
    "toutes",
    "niveaux",
    "urgence",
}

_FRENCH_FUNCTION_WORDS = {
    "a", "au", "aux", "ce", "ces", "cet", "d", "de", "des", "du", "en",
    "et", "l", "la", "le", "les", "ma", "mes", "mon", "nos", "ou", "par",
    "sa", "ses", "son", "sur", "un", "une", "vos", "y",
}

_SAFE_MORPH_SYNONYMS: dict[str, tuple[str, ...]] = {
    "alu": ("aluminium",),
    "auto": ("auto",),
    "voiture": ("auto",),
    "vehicule": ("auto",),
    "automobile": ("auto",),
    "mathematiques": ("maths",),
    "mathematique": ("maths",),
    "refrigerateur": ("frigo",),
    "frigos": ("frigo",),
    "fours": ("four",),
    "enfants": ("enfant", "baby"),
    "enfant": ("enfants", "baby"),
    "nettoyer": ("nettoyage", "menage"),
    "reparer": ("reparation", "depannage"),
    "repare": ("reparation", "depannage"),
    "climatiseur": ("clim", "climatisation"),
    "climatiseurs": ("clim", "climatisation"),
    "clim": ("climatisation", "climatiseurs"),
    "electrique": ("electricite", "electricien"),
    "electriques": ("electricite", "electricien"),
    "aluminium": ("aluminium", "alu"),
    "peindre": ("peinture", "peintre"),
    "tondre": ("gazon", "jardinier"),
    "couper": ("taille", "coiffure"),
    "ouverture": ("ouverture", "serrurier"),
    "cles": ("serrure", "serrurier"),
    "cle": ("serrure", "serrurier"),
    "fuites": ("fuite", "fuites"),
    "fuite": ("fuite", "fuites"),
}


def _norm_tokens(text: str) -> list[str]:
    clean = strip_accents(text.replace("’", "'").lower())
    return re.findall(r"[a-z0-9]+", clean)


def _is_clause_grounded(clause: str, provider: ProviderMatch) -> tuple[bool, str]:
    """Verify every content word (including short words like gaz, wc, pc, bac) maps to provider profile."""
    profile_tokens = _norm_tokens(f"{provider.categorie} {provider.description}")
    profile_stems = {tok[:4] for tok in profile_tokens if len(tok) >= 4}
    profile_set = set(profile_tokens)

    for tok in _norm_tokens(clause):
        if tok in _FRENCH_FUNCTION_WORDS or tok in _NEUTRAL_PHRASE_WORDS or tok.isdigit():
            continue
        if tok in profile_set:
            continue
        if len(tok) >= 4 and tok[:4] in profile_stems:
            continue
        syn_targets = _SAFE_MORPH_SYNONYMS.get(tok, ())
        if any(s in profile_set or (len(s) >= 4 and s[:4] in profile_stems) for s in syn_targets):
            continue
        return False, f"ungrounded_word:{tok}"
    return True, "ok"


def validate_specialty_clause(clause: str, provider: ProviderMatch) -> tuple[bool, str]:
    """Strictly validate the short LLM specialty phrase before deterministic assembly."""
    cleaned = clause.strip().strip(",")
    if not cleaned:
        return False, "empty_clause"

    words = cleaned.split()
    if len(words) < 2 or len(words) > 15:
        return False, "clause_length_out_of_bounds"

    if re.search(r"[.!?;]", cleaned):
        return False, "clause_contains_sentence_punctuation"

    lowered = cleaned.lower()
    desc_lower = provider.description.lower()

    for pattern in _FORBIDDEN_CLAIM_PATTERNS:
        if pattern.search(cleaned):
            return False, f"forbidden_claim:{pattern.pattern}"

    if re.search(r"\b(disponible|indisponible|not[ée]|km|proche|situ[ée])\b", lowered):
        return False, "forbidden_factual_word_in_clause"

    if "24/7" in lowered and "24/7" not in desc_lower:
        return False, "invented_24_7"
    if "urgence" in lowered and "urgence" not in desc_lower:
        return False, "invented_urgence"

    desc_nums = {
        round(float(n.replace(",", ".")), 2)
        for n in re.findall(r"\d+(?:[.,]\d+)?", provider.description)
    }
    for raw_num in re.findall(r"\d+(?:[.,]\d+)?", cleaned):
        val = round(float(raw_num.replace(",", ".")), 2)
        if not any(abs(val - ref) < 0.01 for ref in desc_nums):
            return False, f"ungrounded_number:{raw_num}"

    return _is_clause_grounded(cleaned, provider)


def assemble_explanation(specialty_clause: str, provider: ProviderMatch) -> str:
    """Assemble factual distance, quartier, rating, and availability in Python."""
    dist_fr = f"{provider.distance_km:.1f}".replace(".", ",")
    note_fr = f"{provider.note:.1f}".replace(".", ",")
    loc_prefix = (
        f"Proche de chez vous ({dist_fr} km)"
        if provider.distance_km <= 3.0
        else f"Situé à {provider.quartier} ({dist_fr} km)"
    )
    avail_suffix = "" if provider.disponible else ", actuellement indisponible"
    clause_clean = specialty_clause.strip().strip(".,;: ")
    return f"{loc_prefix}, {clause_clean}, noté {note_fr}/5{avail_suffix}."


def build_fallback_explanation(provider: ProviderMatch) -> str:
    """Construct a guaranteed fact-accurate 1-sentence French explanation from data."""
    desc_clean = provider.description.strip().rstrip(".")
    return assemble_explanation(f"spécialisé en {desc_clean}", provider)


def _count_sentences(text: str) -> int:
    """Count sentences while ignoring decimal commas/dots inside numbers."""
    masked = re.sub(r"\d+[.,]\d+", "NUM", text.strip())
    masked = re.sub(r"24/7", "24_7", masked)
    chunks = [chunk.strip() for chunk in re.split(r"[.!?]+", masked) if chunk.strip()]
    return len(chunks)


def validate_explanation(
    text: str,
    provider: ProviderMatch,
    known_quartiers: set[str] | None = None,
) -> tuple[bool, str]:
    """Validate a complete 1-sentence French explanation against strict anti-hallucination rules."""
    cleaned = text.strip()
    if not cleaned:
        return False, "empty_explanation"

    if _count_sentences(cleaned) != 1:
        return False, "not_single_sentence"

    lowered = cleaned.lower()
    desc_lower = provider.description.lower()
    own_quartier = provider.quartier.lower()

    for pattern in _FORBIDDEN_CLAIM_PATTERNS:
        if pattern.search(cleaned):
            return False, f"forbidden_claim:{pattern.pattern}"

    if known_quartiers:
        for quartier in known_quartiers:
            q_low = quartier.lower().strip()
            if q_low and q_low != own_quartier and q_low not in own_quartier:
                if re.search(rf"\b{re.escape(q_low)}\b", lowered):
                    return False, f"wrong_quartier:{quartier}"

    if "24/7" in lowered and "24/7" not in desc_lower:
        return False, "invented_24_7"
    if "urgence" in lowered and "urgence" not in desc_lower:
        return False, "invented_urgence"

    # Reject "disponible" unless it appears as "indisponible" or "non disponible".
    masked_avail = re.sub(r"\b(indisponible|non\s+disponible)\b", "", lowered)
    if re.search(r"\bdisponible\b", masked_avail):
        return False, "ungrounded_disponible_claim"

    # Enforce strict role-bound numeric validation (distance != rating!).
    rating_matches = list(re.finditer(r"(\d+(?:[.,]\d+)?)\s*/\s*5\b", cleaned))
    for match in rating_matches:
        val = round(float(match.group(1).replace(",", ".")), 2)
        if abs(val - round(provider.note, 1)) >= 0.051:
            return False, f"wrong_rating:{match.group(1)}"

    dist_matches = list(re.finditer(r"(\d+(?:[.,]\d+)?)\s*km\b", cleaned, re.IGNORECASE))
    for match in dist_matches:
        val = round(float(match.group(1).replace(",", ".")), 2)
        allowed_dist = {
            round(provider.distance_km, 1),
            round(provider.distance_km, 2),
            float(int(round(provider.distance_km))),
        }
        if not any(abs(val - ref) < 0.051 for ref in allowed_dist):
            return False, f"wrong_distance:{match.group(1)}"

    # Check any remaining numeric tokens outside "<note>/5" and "<dist> km".
    scrubbed = re.sub(r"\d+(?:[.,]\d+)?\s*/\s*5\b", "", cleaned)
    scrubbed = re.sub(r"\d+(?:[.,]\d+)?\s*km\b", "", scrubbed, flags=re.IGNORECASE)
    desc_nums = {
        round(float(n.replace(",", ".")), 2)
        for n in re.findall(r"\d+(?:[.,]\d+)?", provider.description)
    }
    for raw_num in re.findall(r"\d+(?:[.,]\d+)?", scrubbed):
        val = round(float(raw_num.replace(",", ".")), 2)
        if not any(abs(val - ref) < 0.01 for ref in desc_nums):
            return False, f"ungrounded_number:{raw_num}"

    if not provider.disponible and "indisponible" not in lowered and "non disponible" not in lowered:
        return False, "missing_unavailability_notice"

    if provider.disponible and "indisponible" in lowered:
        return False, "false_unavailability_claim"

    return True, "ok"


# ---------------------------------------------------------------------------
# Gemini Client Wrapper
# ---------------------------------------------------------------------------

class GeminiLLMClient:
    """Thin, fault-tolerant Gemini client with structured JSON outputs and telemetry."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int = 3,
    ) -> None:
        raw_key = api_key if api_key is not None else (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", ""))
        self.api_key = raw_key.strip()
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.max_retries = max_retries
        self._client = None

        if self.api_key:
            try:
                from google import genai

                self._client = genai.Client(api_key=self.api_key)
            except Exception:
                self._client = None

    @property
    def is_available(self) -> bool:
        """Return True when a Gemini client is initialized with a non-empty API key."""
        return self._client is not None

    def _call_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[BaseModel],
        usage: TokenUsage,
        max_output_tokens: int = 700,
    ) -> BaseModel | None:
        """Invoke Gemini with JSON schema enforcement, model fallback, and retries."""
        if not self._client:
            return None

        from google.genai import types

        config_kwargs: dict[str, object] = {
            "system_instruction": system_prompt,
            "temperature": 0.0,
            "max_output_tokens": max_output_tokens,
            "response_mime_type": "application/json",
            "response_schema": schema,
        }

        candidates = [
            self.model,
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-2.5-flash-lite",
        ]
        models_to_try = list(dict.fromkeys(candidates))

        for active_model in models_to_try:
            active_kwargs = dict(config_kwargs)
            if active_model.startswith("gemini-2.5"):
                active_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            active_config = types.GenerateContentConfig(**active_kwargs)

            for attempt in range(self.max_retries):
                start = time.perf_counter()
                try:
                    response = self._client.models.generate_content(
                        model=active_model,
                        contents=user_prompt,
                        config=active_config,
                    )
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    meta = getattr(response, "usage_metadata", None)
                    prompt_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
                    comp_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
                    thoughts_tok = int(getattr(meta, "thoughts_token_count", 0) or 0)
                    api_total = int(getattr(meta, "total_token_count", 0) or 0)
                    usage.add(
                        prompt_tok,
                        comp_tok,
                        elapsed_ms,
                        model=active_model,
                        thoughts_tokens=thoughts_tok,
                        api_total_tokens=api_total,
                    )

                    if getattr(response, "parsed", None) is not None:
                        return response.parsed
                    if getattr(response, "text", None):
                        return schema.model_validate_json(response.text)
                    return None
                except Exception as exc:
                    msg = str(exc).lower()
                    is_rate_limit = any(code in msg for code in ("429", "quota", "resource_exhausted"))
                    is_model_unavailable = any(code in msg for code in ("404", "not_found"))
                    is_transient = is_rate_limit or any(
                        code in msg for code in ("503", "rate", "timeout", "unavailable")
                    )
                    if is_model_unavailable and active_model != models_to_try[-1]:
                        break
                    if is_transient and attempt < self.max_retries - 1:
                        delay = (4.0 * (2**attempt)) if is_rate_limit else (1.5 * (2**attempt))
                        time.sleep(delay)
                        continue
                    if is_rate_limit and active_model != models_to_try[-1]:
                        break
                    return None
        return None

    def analyze_query(
        self,
        raw_query: str,
        providers: Iterable[Provider],
        usage: TokenUsage,
    ) -> QueryIntent:
        """Interpret raw user query (Part A) into normalized French intent and provider relevance."""
        catalog = [
            {"id": p.id, "categorie": p.categorie, "description": p.description}
            for p in providers
        ]
        user_prompt = (
            f"Demande client : {json.dumps(raw_query, ensure_ascii=False)}\n\n"
            f"Catalogue des prestataires :\n{json.dumps(catalog, ensure_ascii=False)}"
        )

        parsed = self._call_structured(
            system_prompt=INTENT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=_LLMIntentPayload,
            usage=usage,
            max_output_tokens=600,
        )

        if isinstance(parsed, _LLMIntentPayload):
            scores = {
                item.id: min(1.0, max(0.0, float(item.score)))
                for item in parsed.provider_scores
            }
            return QueryIntent(
                raw_query=raw_query,
                detected_language=parsed.detected_language,
                intent_fr=parsed.intent_fr.strip() or raw_query,
                is_supported_service=parsed.is_supported_service,
                matched_categories=parsed.matched_categories,
                provider_relevance=scores,
                reason=parsed.reason,
                used_llm=True,
            )

        # Offline / fallback path when API key is missing or Gemini call fails.
        expanded = expand_preserving_accents(raw_query)
        return QueryIntent(
            raw_query=raw_query,
            detected_language="unknown",
            intent_fr=expanded or raw_query,
            is_supported_service=True,
            matched_categories=[],
            provider_relevance={},
            reason="Mode dégradé hors-ligne (LLM indisponible)",
            used_llm=False,
        )

    def generate_explanations(
        self,
        raw_query: str,
        intent_fr: str,
        matches: list[ProviderMatch],
        usage: TokenUsage,
        known_quartiers: set[str] | None = None,
    ) -> list[ProviderMatch]:
        """Generate grounded 1-sentence French explanations using factual assembly + strict LLM check."""
        if not matches:
            return matches

        # Pass ONLY category and description to the LLM; factual fields are built in Python.
        specialty_payload = [
            {
                "id": m.id,
                "categorie": m.categorie,
                "description": m.description,
            }
            for m in matches
        ]
        user_prompt = (
            f"Demande client : {json.dumps(raw_query, ensure_ascii=False)}\n"
            f"Besoin identifié : {json.dumps(intent_fr, ensure_ascii=False)}\n\n"
            f"Prestataires sélectionnés :\n{json.dumps(specialty_payload, ensure_ascii=False)}"
        )

        parsed = self._call_structured(
            system_prompt=EXPLANATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=_LLMSpecialtiesPayload,
            usage=usage,
            max_output_tokens=450,
        )

        generated_map: dict[str, str] = {}
        if isinstance(parsed, _LLMSpecialtiesPayload):
            generated_map = {item.id: item.specialite_fr.strip() for item in parsed.specialties}

        for item in matches:
            clause = generated_map.get(item.id, "")
            if clause:
                clause_ok, _ = validate_specialty_clause(clause, item)
                if clause_ok:
                    assembled = assemble_explanation(clause, item)
                    full_ok, _ = validate_explanation(
                        assembled, item, known_quartiers=known_quartiers
                    )
                    if full_ok:
                        item.explication = assembled
                        item.explanation_validated = True
                        continue
            item.explication = build_fallback_explanation(item)
            item.explanation_validated = False

        return matches
