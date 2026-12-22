"""Root-level convenience entry point exposing match(texte, lat, lng) and quick CLI usage."""

from __future__ import annotations

import argparse
import json

from matchy.engine import MatchingEngine, match

__all__ = ["MatchingEngine", "match"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tester rapidement match(texte, lat, lng) depuis le terminal."
    )
    parser.add_argument("texte", help="Demande client (français, darija, ou mixte)")
    parser.add_argument("lat", type=float, help="Latitude du client (ex: 35.846)")
    parser.add_argument("lng", type=float, help="Longitude du client (ex: 10.606)")
    parser.add_argument("--no-explain", action="store_true", help="Désactiver les explications LLM (Partie B)")
    args = parser.parse_args()

    result = match(args.texte, args.lat, args.lng, explain=not args.no_explain)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
