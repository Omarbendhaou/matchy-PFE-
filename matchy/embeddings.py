"""Dense multilingual semantic embeddings with disk caching and TF-IDF fallback."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from matchy.models import Provider
from matchy.preprocessor import LexicalMatcher


DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"


def _cosine_similarity_matrix(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarities between a 1D query vector and 2D provider matrix."""
    q_norm = np.linalg.norm(query_vec)
    if q_norm == 0.0:
        return np.zeros(doc_matrix.shape[0], dtype=np.float32)
    doc_norms = np.linalg.norm(doc_matrix, axis=1)
    safe_norms = np.where(doc_norms == 0.0, 1.0, doc_norms)
    return (doc_matrix @ query_vec) / (safe_norms * q_norm)


def _calibrate_cosine(raw_sim: float, low: float, high: float) -> float:
    """Map model-specific raw cosine band [low, high] linearly onto [0, 1].

    Dense embedding models (e.g. multilingual-e5) naturally cluster even unrelated
    sentences around ~0.65-0.72 cosine similarity. Subtracting the empirical noise
    floor prevents unrelated providers from appearing 70% relevant.
    """
    if high <= low:
        return float(np.clip(raw_sim, 0.0, 1.0))
    return float(np.clip((raw_sim - low) / (high - low), 0.0, 1.0))


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str):
    """Cache the loaded SentenceTransformer instance across engine instantiations."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


class EmbeddingMatcher:
    """Computes dense semantic similarity over provider profiles.

    Supports three backends configured via EMBEDDING_BACKEND:
    - "local": sentence-transformers (default: intfloat/multilingual-e5-small)
    - "gemini": Google Gemini embeddings (gemini-embedding-001)
    - "tfidf": offline scikit-learn word + char n-gram fallback
    """

    def __init__(
        self,
        providers: list[Provider],
        backend: str | None = None,
        local_model_name: str | None = None,
        gemini_model_name: str | None = None,
        gemini_api_key: str | None = None,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ) -> None:
        self.providers = providers
        self.backend = (backend or os.getenv("EMBEDDING_BACKEND", "local")).lower().strip()
        self.local_model_name = local_model_name or os.getenv(
            "LOCAL_EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
        )
        self.gemini_model_name = gemini_model_name or os.getenv(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
        )
        self.gemini_api_key = (
            gemini_api_key
            if gemini_api_key is not None
            else (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", ""))
        ).strip()
        self.cache_dir = Path(cache_dir)

        self._lexical = LexicalMatcher(providers)
        self._st_model = None
        self._genai_client = None
        self._provider_matrix: np.ndarray | None = None
        self.active_backend = "tfidf"

        self._initialize_backend()

    def _profiles_hash(self) -> str:
        payload = json.dumps(
            [{"id": p.id, "text": p.profile_text()} for p in self.providers],
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _cache_path(self, tag: str) -> Path:
        safe_tag = tag.replace("/", "_").replace(":", "_")
        return self.cache_dir / f"embeddings_{safe_tag}_{self._profiles_hash()}.json"

    def _load_cached_matrix(self, tag: str) -> np.ndarray | None:
        path = self._cache_path(tag)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            matrix = np.asarray(data["vectors"], dtype=np.float32)
            if matrix.shape[0] == len(self.providers):
                return matrix
        except Exception:
            return None
        return None

    def _save_cached_matrix(self, tag: str, matrix: np.ndarray) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self._cache_path(tag)
            path.write_text(
                json.dumps({"vectors": matrix.tolist()}),
                encoding="utf-8",
            )
        except OSError:
            # Caching is an optimization only; never crash if directory is read-only.
            pass

    def _initialize_backend(self) -> None:
        if self.backend == "local":
            if self._init_local_model():
                return
        if self.backend in {"gemini", "local"} and self.gemini_api_key:
            if self._init_gemini_embeddings():
                return
        self.active_backend = "tfidf"

    def _init_local_model(self) -> bool:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        try:
            self._st_model = _load_sentence_transformer(self.local_model_name)
            cached = self._load_cached_matrix(f"local_{self.local_model_name}")
            if cached is not None:
                self._provider_matrix = cached
            else:
                texts = [self._format_doc(p.profile_text()) for p in self.providers]
                vectors = self._st_model.encode(texts, normalize_embeddings=True)
                self._provider_matrix = np.asarray(vectors, dtype=np.float32)
                self._save_cached_matrix(f"local_{self.local_model_name}", self._provider_matrix)
            self.active_backend = "local"
            return True
        except Exception:
            self._st_model = None
            return False

    def _init_gemini_embeddings(self) -> bool:
        try:
            from google import genai

            self._genai_client = genai.Client(api_key=self.gemini_api_key)
            cached = self._load_cached_matrix(f"gemini_{self.gemini_model_name}")
            if cached is not None:
                self._provider_matrix = cached
            else:
                texts = [p.profile_text() for p in self.providers]
                resp = self._genai_client.models.embed_content(
                    model=self.gemini_model_name,
                    contents=texts,
                )
                vectors = [emb.values for emb in resp.embeddings]
                self._provider_matrix = np.asarray(vectors, dtype=np.float32)
                self._save_cached_matrix(
                    f"gemini_{self.gemini_model_name}", self._provider_matrix
                )
            self.active_backend = "gemini"
            return True
        except Exception:
            self._genai_client = None
            return False

    def _is_e5_model(self) -> bool:
        return "e5" in self.local_model_name.lower()

    def _format_doc(self, text: str) -> str:
        return f"passage: {text}" if self._is_e5_model() else text

    def _format_query(self, text: str) -> str:
        return f"query: {text}" if self._is_e5_model() else text

    def score_all(self, normalized_query_fr: str) -> dict[str, float]:
        """Return calibrated embedding similarity scores in [0, 1] for all providers."""
        if not normalized_query_fr.strip():
            return {p.id: 0.0 for p in self.providers}

        if self.active_backend == "local" and self._st_model is not None and self._provider_matrix is not None:
            q_vec = self._st_model.encode(
                [self._format_query(normalized_query_fr)],
                normalize_embeddings=True,
            )[0]
            sims = _cosine_similarity_matrix(np.asarray(q_vec, dtype=np.float32), self._provider_matrix)
            low, high = (0.76, 0.92) if self._is_e5_model() else (0.25, 0.78)
            return {
                p.id: _calibrate_cosine(float(sims[idx]), low=low, high=high)
                for idx, p in enumerate(self.providers)
            }

        if self.active_backend == "gemini" and self._genai_client is not None and self._provider_matrix is not None:
            try:
                resp = self._genai_client.models.embed_content(
                    model=self.gemini_model_name,
                    contents=normalized_query_fr,
                )
                q_vec = np.asarray(resp.embeddings[0].values, dtype=np.float32)
                sims = _cosine_similarity_matrix(q_vec, self._provider_matrix)
                return {
                    p.id: _calibrate_cosine(float(sims[idx]), low=0.48, high=0.82)
                    for idx, p in enumerate(self.providers)
                }
            except Exception:
                pass

        return self._lexical.score_all(normalized_query_fr)
