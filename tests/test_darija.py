"""Tests dedicated to Tunisian Darija preprocessing and blind offline behavior."""

from __future__ import annotations

import pytest

from evaluate import evaluate_csv
from matchy.preprocessor import expand_darija_tokens, expand_preserving_accents


def test_darija_clitic_and_arabizi_expansion() -> None:
    expanded = expand_darija_tokens("elghassela felkoujina w sabbek")
    assert "machine a laver" in expanded
    assert "cuisine" in expanded
    assert "plombier" in expanded

    # Ensure common French pronoun "me" is NEVER expanded as Darija "eau/plomberie".
    french_safe = expand_darija_tokens("il me faut un dentiste")
    assert "plomberie" not in french_safe
    assert "eau" not in french_safe

    preserved = expand_preserving_accents("J'ai un problème filkoujina")
    assert "J'ai un problème" in preserved
    assert "cuisine" in preserved


def test_blind_benchmark_tfidf_offline_mode(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_BACKEND", "tfidf")
    summary = evaluate_csv("tests/blind_benchmark_requests.csv", explain=False)
    assert summary["total"] == 20
    assert summary["llm_used_count"] == 0
    neg_hits = sum(1 for r in summary["rows"] if r["expected"] == "AUCUN" and r["is_top1"])
    assert neg_hits >= 5
    assert summary["top1_hits"] >= 16


def test_blind_benchmark_local_embeddings_offline(monkeypatch) -> None:
    pytest.importorskip("sentence_transformers")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_BACKEND", "local")
    summary = evaluate_csv("tests/blind_benchmark_requests.csv", explain=False)
    assert summary["total"] == 20
    assert summary["llm_used_count"] == 0
    neg_hits = sum(1 for r in summary["rows"] if r["expected"] == "AUCUN" and r["is_top1"])
    assert neg_hits >= 6
    assert summary["top1_hits"] >= 16
