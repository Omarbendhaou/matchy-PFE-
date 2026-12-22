# Matchy+ · Moteur de Matching IA & Géolocalisation (`PFE-AI-06`)

Moteur hybride de recommandation de prestataires autour de Sousse combinant **compréhension sémantique multilingue** (français, darija tunisien en Arabizi et arabe, fautes de frappe, demandes implicites), **géolocalisation Haversine**, **règles métier strictes** et **explications LLM ancrées sans invention**.

---

## 1. Installation & Lancement rapide

```bash
# 1. Créer un environnement virtuel et installer les dépendances
python -m venv .venv
# Windows : .venv\Scripts\activate   |   macOS/Linux : source .venv/bin/activate
pip install -r requirements.txt

# 2. Configurer votre clé Gemini (ne jamais commiter ni inclure .env dans un .zip)
# Windows : copy .env.example .env   |   macOS/Linux : cp .env.example .env
# Renseigner GEMINI_API_KEY=... dans .env (ou en variable d'environnement shell)
```

### Commandes principales

```bash
# Évaluation standard (Tâche A5) sur n'importe quel CSV au même format
python evaluate.py requests.csv

# Évaluation avec explications LLM (Partie B) et suivi LLM vs fallback template
python evaluate.py requests.csv --explain --verbose --delay 2.5
python evaluate.py tests/blind_benchmark_requests.csv --explain --verbose --delay 2.5

# Requête unitaire en terminal ou serveur web FastAPI + carte interactive
python matching.py "il y a de l'eau partout dans ma cuisine" 35.836 10.596
python api.py   # puis http://127.0.0.1:8000 (Swagger : /docs)

# Tests automatisés
pytest -v
```

> **Important (archive `.zip`) :** ne compressez jamais `.env` ni `docs/interview_line_by_line_guide.pdf`. Utilisez `git archive -o matchyplus.zip HEAD` ou copiez uniquement les fichiers suivis.

---

## 2. Architecture du Pipeline

```text
Demande brute (texte, lat, lng)
   │
   ├──► [Partie A1] Gemini LLM (temp=0, JSON structuré, aveugle aux notes/GPS/dispo)
   │       └─► Traduit darija / fautes / implicite -> intent_fr
   │       └─► Détecte les cas hors catalogue (is_supported_service = false -> AUCUN)
   │       └─► Score sémantique par prestataire (S_llm)
   │       (Si LLM indisponible -> mode dégradé explicite + seuil strict 0.54)
   │
   ├──► [Partie A2] Embeddings locaux (intfloat/multilingual-e5-small) + TF-IDF
   │       └─► Similarité cosinus calibrée sur intent_fr (S_emb) + signal lexical (S_lex)
   │
   ├──► [Partie A3] Scoring composite + Haversine + Invariant disponibilité
   │       └─► Classement Top-5 | Indisponible jamais en #1
   │
   └──► [Partie B] Assemblage factuel en Python + Clause spécialité LLM validée
           └─► Distance, quartier, note et disponibilité générés en code (zéro confusion)
           └─► Clause LLM vérifiée mot à mot contre `description` + fallback template
```

---

## 3. Formule de Score & Justification

Les candidats passent d'abord un **seuil sémantique** ($S_{\text{sem}} \ge 0.45$ avec LLM ; **seuil durci à `0.54` en mode dégradé hors-ligne** afin de rejeter les requêtes hors catalogue tout en gardant la tolérance aux fautes de frappe et synonymes courants). Si le LLM est indisponible et qu'aucun candidat ne franchit le seuil, le moteur renvoie `status = "offline_uncertain"` et indique honnêtement qu'il n'a pas pu interpréter la demande sans LLM (au lieu d'affirmer à tort qu'aucun prestataire ne convient).

$$\text{Score}(q, p) = \Big( 0.55 \cdot S_{\text{sem}}(q, p) + 0.30 \cdot S_{\text{dist}}(d) + 0.15 \cdot S_{\text{note}}(n) \Big) \times \alpha_{\text{dispo}}(p)$$

- **Pertinence sémantique ($S_{\text{sem}} \in [0, 1]$, poids `0.55`) :** fusion `0.70 * S_llm + 0.25 * S_emb + 0.05 * S_lex` (veto à `0.0` si le LLM rejette la sous-spécialité, ex. *maths* vs *français*). Hors-ligne : `0.80 * S_emb + 0.20 * S_lex`.
- **Distance ($S_{\text{dist}} = \frac{1}{1 + d_{\text{km}} / 6.0}$, poids `0.30`) :** distance Haversine ($R = 6371\text{ km}$). La décroissance douce ($d_0 = 6\text{ km}$) pénalise fortement 13 km (`0.32`) face à 0,2 km (`0.97` — ex. `R02` Msaken `P04` > `P02`), tout en différenciant Sousse et Monastir (~21 km, `0.22`).
- **Note ($S_{\text{note}} = (\text{note} / 5.0)^2$, poids `0.15`) :** les notes étant groupées entre `4.0` et `4.9`, le carré accentue l'écart qualitatif (`0.64` vs `0.96`).
- **Disponibilité ($\alpha_{\text{dispo}}$ et partition stricte) :** les disponibles passent toujours avant les indisponibles (`× 0.40`). Si aucun disponible ne correspond, le moteur renvoie `status = "no_available_provider"` avec une liste vide : **un prestataire non disponible ne sort jamais en n°1** (ex. `P03`).

---

## 4. Partie B · Prompts, Anti-Invention & Coût

### Prompts exacts utilisés (`matchy/llm.py`)

**Prompt Partie A (`INTENT_SYSTEM_PROMPT` — vocabulaire général darija, sans exemples copiés des tests) :**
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

**Prompt Partie B (`EXPLANATION_SYSTEM_PROMPT`) :**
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

### Comment nous évitons les inventions (architecture hybride + validation stricte)

1. **Faits assemblés en Python (`assemble_explanation`) :** le LLM de la Partie B ne reçoit **ni `distance_km`, ni `note`, ni `quartier`, ni `disponible`**. Tous les éléments factuels (`Proche de chez vous (1,2 km)` / `Situé à <quartier>`, `noté 4,9/5`, `actuellement indisponible`) sont construits déterministement en code — rendant impossible toute confusion du type *« noté 1,4/5 »* ou *« situé dans un autre quartier »*.
2. **Validation lexicale et sémantique stricte (`validate_specialty_clause` + `validate_explanation`) :** rejette toute mention temporelle (*ce soir*, *demain*, *rapide*, *disponible*), toute appréciation subjective (*apprécié de ses clients*, *meilleur*, *fiable*), tout nombre absent de `description`, tout `24/7` ou `urgence` absent de `description`, et vérifie **chaque mot métier (y compris les mots courts `<= 3` lettres comme `gaz`, `wc`, `pc`, `bac`, `alu`)** contre `categorie + description`.
3. **Repli déterministe tracé & comptabilisation des tokens de réflexion :** toute clause rejetée bascule vers `spécialisé en <description>` et est comptabilisée (`Template`). `TokenUsage` comptabilise explicitement `prompt_token_count`, `candidates_token_count`, **`thoughts_token_count`** et `total_token_count`.

### Coût mesuré par appel (temps & tokens)

Mesures relevées localement :
- **Mode hors-ligne TF-IDF pur :** `9–12 ms/requête`, `0` token.
- **Mode hors-ligne `e5-small` :** `~93–113 ms/requête`, `0` token.
- **Mode complet (`gemini-3.5-flash-lite`, `--explain --delay 2.5`, incluant `thoughts_token_count`) :** `22 178` tokens sur `requests.csv` (`~2 218` tokens / requête, `10 527 ms/requête`) et `40 627` tokens sur `blind_benchmark_requests.csv` (`~2 031` tokens / requête, `5 383 ms/requête`).

---

## 5. Résultats mesurés (hors-ligne vs Gemini complet)

`tests/blind_benchmark_requests.csv` contient 20 demandes inédites (français, darija tunisien, sous-spécialités, disponibilité `P03`, et 8 cas `AUCUN` comme *traiteur*, *natation*, *pressing*, *tailleur `5ayyat`*, *maçon `banni`*, *dentiste*, *avocat*, *chat blessé*) absentes du prompt.

| Mode | Jeu de test | Top-1 | Top-3 | Détails vérifiés |
|---|---|---:|---:|---|
| Hors-ligne TF-IDF pur (sans `e5-small` ni LLM) | `requests.csv` (10 ex.) | **8/10 (80,0%)** | 8/10 | `plonbier`, `R05` OK ; `R10` -> `offline_uncertain` (`9 ms/req`) |
| Hors-ligne TF-IDF pur (sans `e5-small` ni LLM) | `tests/blind_benchmark_requests.csv` (20 ex.) | **16/20 (80,0%)** | 16/20 | Rejette *dentiste*, *avocat*, *traiteur*, *chat*, *5ayyat* (`10 ms/req`) |
| Hors-ligne `e5-small` (sans LLM) | `requests.csv` (10 ex.) | **9/10 (90,0%)** | 9/10 | `R02` (`P04` #1) OK ; `R10` -> `offline_uncertain` |
| Complet (`gemini-3.5-flash-lite` + `e5-small`) | `requests.csv` (10 ex.) | **10/10 (100%)** | **10/10 (100%)** | `10/10` appels LLM · `17/23` LLM validées, `6/23` repli template |
| Complet (`gemini-3.5-flash-lite` + `e5-small`) | `tests/blind_benchmark_requests.csv` (20 ex.) | **20/20 (100%)** | **20/20 (100%)** | `20/20` appels LLM · `18/23` LLM validées, `5/23` repli template |
| Complet (`gemini-3.5-flash-lite` + `e5-small`) | Suite de stress interne (40 ex. inédits) | **39/40 (97,5%)** | **40/40 (100%)** | `39/40` LLM (`S12` en repli hors-ligne, `P10` #2) · arabe & implicite `10/10` · `39/54` LLM validées |

---

## 6. Limites & Pistes d'amélioration

### 3 limites actuelles
1. **Dépendance au LLM pour l'implicite complexe et les cas négatifs proches :** sans LLM (mode hors-ligne `offline_uncertain`), les requêtes purement implicites sans mot-clé métier (`R10` *« perdu mes clés »*) sont honnêtement refusées par le seuil (`0.54`) plutôt que de renvoyer un faux prestataire.
2. **Passage à l'échelle :** envoyer les descriptions dans le prompt fonctionne sous 60 prestataires (`_select_candidates_for_llm`), mais requiert une base vectorielle (`pgvector` / Qdrant) au-delà de quelques milliers de profils.
3. **Distance à vol d'oiseau (Haversine) :** ignore la topologie routière et le trafic autour de Sousse.

### Ce que je ferais avec plus de temps
1. **Temps de trajet réel** via OSRM / OpenRouteService au lieu de la distance Haversine.
2. **Cross-Encoder multilingue léger** (`bge-reranker-v2-m3`) affiné sur des paires darija/français pour rendre le mode hors-ligne performant même sur l'implicite (`R10`).
3. **Learning-to-Rank** à partir des réservations réelles et question de clarification en cas d'ambiguïté.

---

## 7. Transparence sur les outils IA utilisés

Conformément aux consignes du test, l'assistant IA **Antigravity (Gemini)** a été utilisé pour structurer l'architecture, écrire les modules, les tests (`pytest`) et l'interface web. L'ensemble de la logique, de la formule de score, des garde-fous et des corrections a été vérifié et maîtrisé ligne par ligne.
