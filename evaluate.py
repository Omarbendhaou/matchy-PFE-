"""Command-line evaluator for the Matchy+ matching engine.

Required usage (Task A5):
    python evaluate.py requests.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from matchy.engine import DEFAULT_PROVIDERS_PATH, MatchingEngine

# Ensure clean UTF-8 console output on Windows terminals.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

NO_MATCH_LABELS = {"", "AUCUN", "NONE", "NULL", "N/A", "NO_MATCH", "PAS DE PRESTATAIRE"}


def normalize_expected_label(raw: str | None) -> str:
    """Normalize CSV target labels so 'AUCUN' / empty negative cases evaluate uniformly."""
    cleaned = (raw or "").strip()
    if cleaned.upper() in NO_MATCH_LABELS:
        return "AUCUN"
    return cleaned


def evaluate_csv(
    csv_path: str | Path,
    providers_path: str | Path = DEFAULT_PROVIDERS_PATH,
    explain: bool = False,
    delay_seconds: float = 0.0,
    verbose: bool = False,
) -> dict[str, object]:
    """Run MatchingEngine over a labeled CSV file and compute Top-1 and Top-3 accuracy."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier CSV introuvable : {path}")

    engine = MatchingEngine(providers_path=providers_path)

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"Le fichier CSV est vide : {path}")

    total = len(rows)
    top1_hits = 0
    top3_hits = 0
    total_tokens = 0
    total_thoughts_tokens = 0
    total_latency_ms = 0.0
    llm_used_count = 0
    llm_explanations = 0
    fallback_explanations = 0
    results: list[dict[str, object]] = []

    print(
        f"\nEvaluation sur {path.name} ({total} demandes) | "
        f"LLM: {'Gemini (' + engine.llm.model + ')' if engine.llm.is_available else 'Fallback local'} | "
        f"Embeddings: {engine.embeddings.active_backend}"
    )
    print("-" * 108)
    print(f"{'ID':<5} {'Lang':<7} {'Attendu':<8} {'Top-1':<8} {'Top-3':<16} {'Score':<7} {'Dist':<8} {'OK?':<5} {'Texte'}")
    print("-" * 108)

    for idx, row in enumerate(rows):
        req_id = (row.get("id") or f"R{idx + 1}").strip()
        lang = (row.get("langue") or "?").strip()
        texte = (row.get("texte") or "").strip()
        lat = float(row["lat"])
        lng = float(row["lng"])
        expected = normalize_expected_label(row.get("attendu_top1"))

        t0 = time.perf_counter()
        resp = engine.match(texte, lat, lng, explain=explain)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        pred_ids = [m.id for m in resp.matches]
        pred_top1 = pred_ids[0] if pred_ids else "AUCUN"
        is_top1 = pred_top1 == expected
        is_top3 = (pred_top1 == "AUCUN") if expected == "AUCUN" else (expected in pred_ids[:3])

        if is_top1:
            top1_hits += 1
        if is_top3:
            top3_hits += 1

        usage = resp.usage
        total_tokens += int(usage.get("total_tokens", 0) or 0)
        total_thoughts_tokens += int(usage.get("thoughts_tokens", 0) or 0)
        total_latency_ms += wall_ms
        if resp.used_llm:
            llm_used_count += 1
        if explain and resp.matches:
            for item in resp.matches:
                if item.explanation_validated:
                    llm_explanations += 1
                else:
                    fallback_explanations += 1

        top1_score = f"{resp.matches[0].score:.3f}" if resp.matches else "-"
        top1_dist = f"{resp.matches[0].distance_km:.1f}km" if resp.matches else "-"
        top3_str = ",".join(pred_ids[:3]) if pred_ids else "AUCUN"
        used_fallback = resp.degraded_mode
        status_mark = ("OK" if is_top1 else "FAIL") + ("*" if used_fallback else "")
        short_txt = texte if len(texte) <= 40 else texte[:37] + "..."

        print(
            f"{req_id:<5} {lang:<7} {expected:<8} {pred_top1:<8} {top3_str:<16} "
            f"{top1_score:<7} {top1_dist:<8} {status_mark:<5} {short_txt}"
        )

        if verbose or not is_top1 or used_fallback:
            fb_note = " | [MODE DÉGRADÉ HORS-LIGNE : LLM indisponible]" if used_fallback else ""
            print(f"      -> intent_fr: {resp.intent_fr} | status: {resp.status}{fb_note}")
        if explain and resp.matches:
            src_tag = "LLM" if resp.matches[0].explanation_validated else "Template"
            print(f"      -> explication #1 [{src_tag}]: {resp.matches[0].explication}")

        results.append(
            {
                "id": req_id,
                "expected": expected,
                "pred_top1": pred_top1,
                "pred_top3": pred_ids[:3],
                "is_top1": is_top1,
                "is_top3": is_top3,
                "intent_fr": resp.intent_fr,
                "status": resp.status,
            }
        )

        if delay_seconds > 0 and idx < total - 1:
            time.sleep(delay_seconds)

    top1_acc = (top1_hits / total) * 100.0
    top3_acc = (top3_hits / total) * 100.0
    avg_ms = total_latency_ms / total

    print("-" * 108)
    print(f"Top-1 Accuracy : {top1_hits}/{total} ({top1_acc:.1f}%)")
    print(f"Top-3 Accuracy : {top3_hits}/{total} ({top3_acc:.1f}%)")
    print(
        f"Latence moyenne : {avg_ms:.0f} ms/requête | "
        f"Appels avec LLM : {llm_used_count}/{total} | "
        f"Tokens totaux : {total_tokens}"
        + (f" (dont {total_thoughts_tokens} thinking)" if total_thoughts_tokens > 0 else "")
    )
    if explain:
        total_expl = llm_explanations + fallback_explanations
        print(
            f"Explications Partie B : {llm_explanations}/{total_expl} LLM validées | "
            f"{fallback_explanations}/{total_expl} repli vers template"
        )
    print()

    return {
        "total": total,
        "top1_hits": top1_hits,
        "top1_accuracy": round(top1_acc, 2),
        "top3_hits": top3_hits,
        "top3_accuracy": round(top3_acc, 2),
        "avg_latency_ms": round(avg_ms, 1),
        "total_tokens": total_tokens,
        "total_thoughts_tokens": total_thoughts_tokens,
        "llm_used_count": llm_used_count,
        "llm_explanations": llm_explanations,
        "fallback_explanations": fallback_explanations,
        "rows": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Évalue le moteur Matchy+ sur un fichier CSV de demandes."
    )
    parser.add_argument("csv_path", help="Chemin vers le fichier CSV (ex: requests.csv)")
    parser.add_argument(
        "--providers",
        default=str(DEFAULT_PROVIDERS_PATH),
        help="Chemin vers providers.json",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Générer aussi les explications LLM (Partie B) pendant l'évaluation",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Pause (en secondes) entre requêtes pour respecter les quotas gratuits",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Afficher l'intention française interprétée pour chaque requête",
    )
    args = parser.parse_args()

    evaluate_csv(
        csv_path=args.csv_path,
        providers_path=args.providers,
        explain=args.explain,
        delay_seconds=args.delay,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
