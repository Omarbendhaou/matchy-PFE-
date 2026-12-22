"""Text normalization, Tunisian Arabizi fallback hints, and local TF-IDF matcher.

Note on architecture:
- Primary semantic understanding of Darija, typos, and implicit requests is handled
  by the LLM + dense embeddings so unseen expressions work without manual dictionaries.
- This module provides deterministic preprocessing plus a lightweight TF-IDF &
  Tunisian Darija fallback scorer used as a complementary signal and offline safety net.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from matchy.models import Provider

# Curated Tunisian Arabizi / Darija (Latin + Arabic) -> French hints for offline fallback & lexical boost.
DARIJA_HINTS: dict[str, str] = {
    # Plomberie
    "sabbek": "plombier plomberie",
    "sabek": "plombier plomberie",
    "plombier": "plombier plomberie",
    "blombi": "plombier plomberie",
    "robinet": "plomberie robinetterie",
    "koujina": "cuisine",
    "maa": "eau plomberie",
    "tssad": "debouchage plomberie canalisations",
    "tsad": "debouchage plomberie canalisations",
    "lavabo": "plomberie sanitaire debouchage",
    "tsarreb": "fuite eau plomberie",
    "سباك": "plombier plomberie",
    "بلومبي": "plombier plomberie",
    "ماء": "eau plomberie fuite",
    "كوجينة": "cuisine",
    # Electricite
    "trisien": "electricien electricite",
    "trissien": "electricien electricite",
    "trisiti": "electricien electricite courant",
    "dhaw": "lumiere eclairage electricite",
    "dho": "lumiere eclairage electricite",
    "tfa": "panne courant disjoncteur electricite",
    "steg": "compteur steg disjoncteur electricite",
    "stek": "compteur steg disjoncteur electricite",
    "disjoncteur": "disjoncteur electricite depannage",
    "ta7": "panne disjoncteur electricite",
    "تريسيان": "electricien electricite",
    "ضو": "lumiere eclairage electricite",
    "ضوء": "lumiere eclairage electricite",
    # Climatisation
    "klimatizeur": "climatiseur climatisation",
    "clim": "climatiseur climatisation",
    "s5ana": "climatisation chaleur chauffage",
    "skhana": "climatisation chaleur chauffage",
    "chaufage": "chauffage central climatisation",
    "split": "split climatisation clim",
    "yqattar": "clim split reparation climatisation",
    "y9attar": "clim split reparation climatisation",
    "ybared": "climatiseur climatisation frigo",
    "كليماتيزور": "climatiseur climatisation",
    "مكيف": "climatiseur climatisation",
    # Menuiserie
    "nejjar": "menuisier menuiserie bois",
    "najar": "menuisier menuiserie bois",
    "lou7": "bois menuisier portes placards",
    "louh": "bois menuisier portes placards",
    "placard": "placards menuisier bois",
    "korsi": "bois menuisier meubles",
    "tawla": "bois menuisier meubles",
    "chobbek": "fenetres aluminium volets menuiserie",
    "chobek": "fenetres aluminium volets menuiserie",
    "alu": "aluminium fenetres volets baies vitrees",
    "نجار": "menuisier menuiserie bois",
    "شباك": "fenetres aluminium volets menuiserie",
    # Peinture
    "sabba8": "peintre peinture",
    "sabbagh": "peintre peinture",
    "sbegha": "peinture peintre decoration",
    "sbigha": "peinture peintre decoration",
    "dhen": "peintre peinture",
    "ndehnou": "peinture peintre",
    "7it": "mur",
    "rtoba": "etancheite facades peintre peinture",
    "rousouba": "etancheite facades peintre peinture",
    "صباغ": "peintre peinture",
    "دهن": "peintre peinture",
    # Menage
    "menaj": "menage nettoyage",
    "tandhif": "nettoyage menage",
    "tnadhef": "nettoyage femme de menage",
    "nadhef": "nettoyage menage",
    "tapis": "tapis nettoyage menage",
    "zarbia": "tapis nettoyage menage",
    "billar": "vitres nettoyage menage",
    "تنظيف": "nettoyage menage",
    "زربية": "tapis nettoyage menage",
    # Electromenager
    "ghassela": "machine a laver electromenager",
    "makina": "machine a laver electromenager",
    "makinet": "machine a laver electromenager",
    "saboun": "machine a laver electromenager",
    "frijider": "frigo electromenager",
    "thelaja": "frigo electromenager",
    "tallaja": "frigo electromenager",
    "fournou": "four electromenager",
    "غسالة": "machine a laver electromenager",
    "ثلاجة": "frigo electromenager",
    "فرن": "four electromenager",
    # Demenagement
    "n7awel": "demenagement transport meubles camion",
    "nhawel": "demenagement transport meubles camion",
    "ta7wil": "demenagement transport meubles camion",
    "tahwil": "demenagement transport meubles camion",
    "athath": "transport meubles demenagement",
    "kamyoun": "camion transport meubles demenagement",
    "kamion": "camion transport meubles demenagement",
    "نحول": "demenagement transport meubles camion",
    "أثاث": "transport meubles demenagement",
    # Reparation generique
    "ysala7": "reparation depannage",
    "ysalah": "reparation depannage",
    "tsali7": "reparation depannage",
    "tasli7": "reparation depannage",
    # Mecanique auto
    "karhba": "mecanicien auto voiture",
    "karahba": "mecanicien auto voiture",
    "karhabti": "mecanicien auto voiture",
    "mikanisien": "mecanicien auto",
    "pneu": "pneus mecanicien auto",
    "3ajla": "pneus mecanicien auto",
    "ajla": "pneus mecanicien auto",
    "batri": "batterie mecanicien auto",
    "zeyt": "vidange mecanicien auto",
    "frin": "freins mecanicien auto",
    "ميكانيسيان": "mecanicien auto",
    "كرهبة": "mecanicien auto voiture",
    # Serrurerie
    "bab": "porte serrurier ouverture",
    "beb": "porte serrurier ouverture",
    "mefte7": "cle serrurier ouverture porte",
    "mefteh": "cle serrurier ouverture porte",
    "serrure": "serrurier porte serrure",
    "9fel": "serrure changement serrurier",
    "qfel": "serrure changement serrurier",
    "tssaker": "ouverture porte serrurier",
    "tsaker": "ouverture porte serrurier",
    "مفتاح": "cle serrurier ouverture porte",
    "قفل": "serrure changement serrurier",
    # Jardinage
    "jarda": "jardin jardinier gazon",
    "jnina": "jardin jardinier gazon taille haies",
    "gazon": "gazon jardinier jardin",
    "7chich": "gazon taille haies jardinier",
    "chjar": "taille haies jardinier jardin",
    "sa9yan": "arrosage jardinier jardin",
    "جردة": "jardin jardinier gazon",
    # Photographie
    "taswir": "photographe mariage evenements",
    "mosawer": "photographe mariage evenements",
    "3ers": "mariage photographe coiffeuse mariees",
    "3ors": "mariage photographe coiffeuse mariees",
    "khotba": "fiancailles mariage photographe",
    "مصور": "photographe mariage evenements",
    "عرس": "mariage photographe coiffeuse mariees",
    # Coiffure a domicile
    "7ajema": "coiffeuse coiffure maquillage",
    "hajema": "coiffeuse coiffure brushing",
    "coiffeuse": "coiffeuse coiffure brushing maquillage",
    "3roussa": "mariees coiffure brushing maquillage",
    "makiage": "maquillage coiffure domicile",
    "حجامة": "coiffeuse coiffure maquillage",
    # Cours particuliers
    "9raya": "cours particuliers devoirs",
    "qraya": "cours particuliers",
    "ostedh": "cours particuliers",
    # Informatique
    "telifoun": "telephone reparation informatique",
    "pc": "pc ordinateur informatique",
    "tarcha": "reparation pc ordinateur informatique",
    "wifi": "wifi installation informatique",
    "بيسي": "pc ordinateur informatique",
    "تليفون": "telephone reparation informatique",
    # Garde d'enfants
    "sghar": "enfants baby sitter garde enfants",
    "wledi": "enfants baby sitter garde enfants",
    "7adhana": "garde enfants baby sitter",
    "tched": "garde enfants baby sitter",
    "baby": "baby sitter garde enfants",
    "صغار": "enfants baby sitter garde enfants",
}

_CLITIC_PREFIXES = ("fil", "fel", "lil", "bil", "mel", "el", "al")


def _lookup_darija_hint(token: str) -> str | None:
    """Match exact Darija token or strip common Tunisian clitic prefixes (el-, fil-, lil-)."""
    if token in DARIJA_HINTS:
        return DARIJA_HINTS[token]
    for prefix in _CLITIC_PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            stem = token[len(prefix) :]
            if stem in DARIJA_HINTS:
                return DARIJA_HINTS[stem]
    return None


def strip_accents(text: str) -> str:
    """Remove diacritics while preserving base ASCII/Latin characters."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_text(text: str) -> str:
    """Normalize punctuation, whitespace, accents, and repeated typo letters."""
    cleaned = text.replace("’", "'").replace("`", "'").lower().strip()
    cleaned = strip_accents(cleaned)
    # Collapse 3+ repeated characters (e.g. "fuiiiite" -> "fuite") while preserving digits.
    cleaned = re.sub(r"([a-z])\1{2,}", r"\1\1", cleaned)
    cleaned = re.sub(r"[^\w\s']", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def expand_darija_tokens(text: str) -> str:
    """Expand recognized Tunisian Arabizi tokens with French hints for fallback matching."""
    norm = normalize_text(text)
    tokens = norm.split()
    expansions: list[str] = []
    for token in tokens:
        hint = _lookup_darija_hint(token)
        if hint:
            expansions.append(hint)
    if not expansions:
        return norm
    return f"{norm} {' '.join(expansions)}"


def expand_preserving_accents(text: str) -> str:
    """Keep original accented text for neural embeddings while appending Darija hints."""
    norm = normalize_text(text)
    hints = [hint for tok in norm.split() if (hint := _lookup_darija_hint(tok))]
    if not hints:
        return text.strip()
    return f"{text.strip()} ({' '.join(hints)})"


# Sentence-filler stopwords (preserve prepositions like "de"/"du"/"d" to keep French trade bigrams).
_FRENCH_STOPWORDS = {
    "a", "au", "aux", "avec", "besoin", "ce", "ces", "cet", "cherche", "dans",
    "en", "est", "et", "faut", "il", "j", "je", "la", "le", "les", "ma", "me",
    "mes", "mon", "ne", "nos", "nous", "ou", "par", "partout", "pas", "plus",
    "pour", "pouvez", "que", "qui", "s", "sa", "se", "ses", "son", "sont",
    "sous", "sur", "tous", "tout", "toute", "toutes", "trouver", "tu", "un",
    "une", "vos", "votre", "vous", "y",
}


class LexicalMatcher:
    """Dual word + character n-gram TF-IDF similarity matcher with fuzzy typo correction."""

    def __init__(self, providers: list[Provider]) -> None:
        self.providers = providers
        self._catalog_vocab: list[str] = sorted(
            {
                tok
                for p in providers
                for tok in self._clean_tokens(p.profile_text())
                if len(tok) >= 5
            }
        )
        corpus = [" ".join(self._clean_tokens(p.profile_text())) for p in providers]

        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        )
        self.word_matrix = self.word_vectorizer.fit_transform(corpus)
        self.char_matrix = self.char_vectorizer.fit_transform(corpus)

    @staticmethod
    def _clean_tokens(text: str) -> list[str]:
        norm = normalize_text(text.replace("’", " ").replace("'", " "))
        return [tok for tok in norm.split() if tok and tok not in _FRENCH_STOPWORDS]

    def _prepare_query(self, query_text: str) -> str:
        expanded = expand_darija_tokens(query_text.replace("’", " ").replace("'", " "))
        tokens = [tok for tok in expanded.split() if tok and tok not in _FRENCH_STOPWORDS]
        corrected: list[str] = []
        for tok in tokens:
            corrected.append(tok)
            if len(tok) >= 5 and tok not in self._catalog_vocab and tok not in DARIJA_HINTS:
                close = difflib.get_close_matches(tok, self._catalog_vocab, n=1, cutoff=0.80)
                if close:
                    corrected.append(close[0])
        return " ".join(corrected)

    def score_all(self, query_text: str) -> dict[str, float]:
        """Compute lexical similarity in [0, 1] for every provider."""
        prepared = self._prepare_query(query_text)
        if not prepared:
            return {p.id: 0.0 for p in self.providers}

        q_word = self.word_vectorizer.transform([prepared])
        q_char = self.char_vectorizer.transform([prepared])

        word_sims = cosine_similarity(q_word, self.word_matrix)[0]
        char_sims = cosine_similarity(q_char, self.char_matrix)[0]

        scores: dict[str, float] = {}
        for idx, provider in enumerate(self.providers):
            blended = 0.70 * float(word_sims[idx]) + 0.30 * float(char_sims[idx])
            # Rescale short-text TF-IDF cosine range [0, 0.42] onto [0, 1].
            scores[provider.id] = float(np.clip(blended / 0.42, 0.0, 1.0))
        return scores
