"""Thin FastAPI server exposing the Matchy+ matching engine and minimal web UI."""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from matchy.engine import DEFAULT_PROVIDERS_PATH, MatchingEngine

BASE_DIR = Path(__file__).resolve().parent
STATIC_INDEX = BASE_DIR / "static" / "index.html"
REQUESTS_CSV = BASE_DIR / "requests.csv"

app = FastAPI(
    title="Matchy+ AI & Geolocation Matching API",
    description="Moteur de matching sémantique (français / darija) + géolocalisation + explications LLM anti-hallucination.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_engine() -> MatchingEngine:
    return MatchingEngine(providers_path=DEFAULT_PROVIDERS_PATH)


class MatchRequestPayload(BaseModel):
    texte: str = Field(..., min_length=1, description="Demande client en français, darija ou mixte")
    lat: float = Field(..., ge=-90.0, le=90.0, description="Latitude du client")
    lng: float = Field(..., ge=-180.0, le=180.0, description="Longitude du client")
    explain: bool = Field(default=True, description="Générer les explications LLM (Partie B)")


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    """Serve the minimal interactive Matchy+ demo web interface."""
    return FileResponse(STATIC_INDEX)


@app.get("/health")
def health() -> dict[str, object]:
    """Return engine readiness, active embedding backend, and LLM status."""
    engine = get_engine()
    return {
        "status": "ok",
        "providers_count": len(engine.providers),
        "llm_configured": engine.llm.is_available,
        "llm_model": engine.llm.model,
        "embedding_backend": engine.embeddings.active_backend,
    }


@app.get("/providers")
def list_providers() -> list[dict[str, object]]:
    """Return all providers loaded from providers.json."""
    engine = get_engine()
    return [p.model_dump() for p in engine.providers]


@app.get("/examples")
def list_examples() -> list[dict[str, object]]:
    """Return sample requests from requests.csv for quick interactive testing."""
    if not REQUESTS_CSV.exists():
        return []
    with REQUESTS_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


@app.post("/match")
def match_endpoint(payload: MatchRequestPayload) -> dict[str, object]:
    """Match a client request (texte, lat, lng) against providers and generate grounded explanations."""
    engine = get_engine()
    return engine.match(
        texte=payload.texte,
        lat=payload.lat,
        lng=payload.lng,
        explain=payload.explain,
    ).model_dump()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
