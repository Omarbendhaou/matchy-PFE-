# Matchy+ · Moteur de Matching IA & Géolocalisation (`PFE-AI-06`)

Moteur hybride français / darija tunisien (Arabizi, arabe, fautes, implicite) combinant compréhension sémantique (**Gemini + embeddings `e5-small` + TF-IDF**), géolocalisation **Haversine** et explications LLM **ancrées sans invention**.

---

## 1. Lancement rapide

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate   |   macOS/Linux : source .venv/bin/activate
pip install -r requirements.txt

# Copier .env.example -> .env et renseigner GEMINI_API_KEY
# (Sans clé : mode hors-ligne automatique ; EMBEDDING_BACKEND=tfidf pour 0 téléchargement)
python evaluate.py requests.csv --explain --verbose --delay 2.5
python matching.py "il y a de l'eau partout dans ma cuisine" 35.836 10.596
python api.py        # Interface web + carte Sousse : http://127.0.0.1:8000 (Swagger : /docs)
pytest -v            # 24 tests unitaires
```

---

## 2. Formule de score & Règles métier

Seuil sémantique préalable : $S_{\text{sem}} \ge 0.45$ avec LLM (**`0.54` hors-ligne** → sinon `status = "offline_uncertain"` sans inventer de prestataire).

$$\text{Score}(q, p) = \Big( 0.55 \cdot S_{\text{sem}}(q, p) + 0.30 \cdot S_{\text{dist}}(d) + 0.15 \cdot S_{\text{note}}(n) \Big) \times \alpha_{\text{dispo}}(p)$$

- **$S_{\text{sem}}$ (`0.55`) :** `0.70*S_llm + 0.25*S_emb + 0.05*S_lex` (veto à `0.0` si discipline incompatible ; hors-ligne `0.80*S_emb + 0.20*S_lex`).
- **$S_{\text{dist}}$ (`0.30`) :** $1 / (1 + d_{\text{km}} / 6.0)$ via Haversine — pénalise 13 km (`0.32`) face à 0,2 km (`0.97`), tout en différenciant Sousse/Monastir (`0.22`).
- **$S_{\text{note}}$ (`0.15`) :** $(\text{note} / 5.0)^2$ — accentue l'écart entre `4.0` (`0.64`) et `4.9` (`0.96`).
- **Disponibilité ($\alpha_{\text{dispo}}$) :** les disponibles passent toujours avant les indisponibles (`× 0.40`). Si aucun disponible ne correspond, renvoie `[]` (`no_available_provider`) — **un indisponible ne sort jamais n°1** (ex. `P03`).

---

## 3. Partie B · Prompts, Anti-Invention & Coût

### Prompts exacts (`matchy/llm.py`)

**Partie A (`INTENT_SYSTEM_PROMPT`) :**
```text
Tu es le module de compréhension sémantique de Matchy+ (plateforme de services en Tunisie, région de Sousse).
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
   - 0.0 (ou omission) : uniquement si le métier ne convient pas ou pour une discipline incompatible au sein d'une catégorie (ex. maths vs langues, bois vs aluminium).
```

**Partie B (`EXPLANATION_SYSTEM_PROMPT`) :**
```text
Tu es l'assistant rédactionnel de Matchy+.
Pour chaque prestataire JSON fourni (`id`, `categorie`, `description`), rédige UNIQUEMENT un court groupe nominal en français (`specialite_fr`, 3 à 10 mots, commençant par une minuscule, sans point final) décrivant sa spécialité pertinente pour la demande.

RÈGLES STRICTES :
- Exemples de format attendu :
  * "spécialiste des fuites et de la robinetterie"
  * "plombier pour canalisations et dégât des eaux"
  * "adapté pour la réparation de climatiseurs"
- Base-toi UNIQUEMENT sur `categorie` et `description` du prestataire.
- INTERDICTIONS ABSOLUES :
  * Aucun chiffre ou nombre (sauf "24/7" si présent littéralement dans `description`).
  * Aucune mention de distance, quartier, note, prix, tarif, avis clients, qualité subjective ("apprécié", "meilleur", "fiable", "expérimenté"), délai ("rapide", "ce soir", "immédiat"), disponibilité ("disponible") ou nom propre.
```

### Anti-invention & Coût mesuré
- **Faits assemblés en code (`assemble_explanation`) :** le LLM ne voit ni `distance_km`, ni `quartier`, ni `note`, ni `disponible` — ces chiffres sont injectés en Python (zéro confusion distance/note).
- **Validateur strict (`validate_specialty_clause` / `validate_explanation`) :** rejette délais, avis subjectifs, nombres non présents et **tout mot métier non ancré (y compris `<= 3` lettres : `gaz`, `wc`, `pc`, `bac`, `alu`)** ; repli déterministe vers `spécialisé en <description>` tracé dans `evaluate.py`.
- **Coût mesuré (`gemini-3.5-flash-lite`, `thoughts_token_count` inclus) :** `~2 218` tokens/req (`22 178` total, `10,5 s/req`) sur `requests.csv` ; `~2 031` tokens/req (`40 627` total, `5,4 s/req`) sur `blind_benchmark_requests.csv`. Hors-ligne TF-IDF : `9–10 ms/req`, `0` token.

---

## 4. Résultats mesurés

| Mode | Jeu de test | Top-1 | Top-3 | Détails |
|---|---|---:|---:|---|
| Complet (`Gemini + e5-small`) | `requests.csv` (10 ex.) | **10/10 (100%)** | **10/10** | `10/10` LLM · `17/23` explications LLM, `6/23` template |
| Complet (`Gemini + e5-small`) | `tests/blind_benchmark_requests.csv` (20 ex.) | **20/20 (100%)** | **20/20** | `20/20` LLM · `18/23` explications LLM, `5/23` template |
| Complet (`Gemini + e5-small`) | Suite de stress interne (40 ex. inédits) | **39/40 (97,5%)** | **40/40** | `39/40` LLM (`S12` en repli hors-ligne, `P10` #2) · arabe & implicite `10/10` |
| Hors-ligne `e5-small` | `requests.csv` (10 ex.) | **9/10 (90,0%)** | **9/10** | `R02` OK · `R10` -> `offline_uncertain` |
| Hors-ligne TF-IDF pur | `requests.csv` / `blind_benchmark` | **8/10** / **16/20** | **8/10** / **16/20** | `24/24` tests `pytest` passés |

---

## 5. Limites & Pistes d'amélioration

- **3 limites :** (1) sans LLM (`offline_uncertain`), les demandes purement implicites sans mot-clé (`R10`) sont refusées plutôt que devinées ; (2) le passage à l'échelle (> 1 000 profils) nécessitera un pré-filtrage vectoriel (`pgvector`/Qdrant) avant le prompt ; (3) Haversine mesure la distance à vol d'oiseau sans trafic routier.
- **Avec plus de temps :** temps de trajet réel (OSRM), Cross-Encoder multilingue léger (`bge-reranker-v2-m3`) pour renforcer le mode hors-ligne, et Learning-to-Rank sur réservations réelles.

---

## 6. Outils IA utilisés
Assistant **Antigravity (Gemini)** utilisé pour structurer les modules, les tests (`pytest`) et l'interface web ; toute la logique, les garde-fous et les évaluations ont été vérifiés ligne par ligne.
