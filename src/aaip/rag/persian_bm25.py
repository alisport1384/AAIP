"""Persian-aware Okapi BM25+ Lexical Index with ZWNJ normalization & typo rescue.

Empirical Persian IR design choices (validated in Persian-RAG-Academy & persian-retrieval-lab):
1. Search-index normalization unifies Arabic/Persian letters (`ي→ی`, `ك→ک`, `ة→ه`,
   `أ/إ/آ→ا`), maps Persian/Arabic digits (`۰-۹`/`٠-٩`) to ASCII `0-9`, removes Arabic
   diacritics & tatweel, and normalizes ZWNJ (`\\u200c`) consistently on BOTH documents
   and queries — while ALSO emitting joined forms for ZWNJ compounds so `"هوش مصنوعی"`
   matches `"هوش‌مصنوعی"` and `"می‌شود"` matches `"می شود"`.
2. Uses strictly positive BM25+ IDF `log(1 + (N - df + 0.5) / (df + 0.5))` so tiny
   personal knowledge bases (e.g. 2–5 docs where `df > N/2`) NEVER suffer negative IDF!
3. Filters high-frequency Persian & English stopwords so function words do not drown
   domain terms, code identifiers, or section numbers.
4. Character-trigram fuzzy rescue maps OOV query typos (e.g. `"مرخصیی"` -> `"مرخصی"`)
   to the closest indexed vocabulary token.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Final

_DIACRITICS_TATWEEL_RE: Final[re.Pattern[str]] = re.compile(r"[\u0640\u064b-\u065f\u0670]")
_SEARCH_CHAR_MAP: Final[dict[int, str]] = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ئ": "ی",
        "ك": "ک",
        "ة": "ه",
        "ۀ": "ه",
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ؤ": "و",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
    }
)

# Keeps Persian letters, Latin letters, digits, underscores/hyphens inside identifiers (e.g. bge-m3, rag_search)
_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"[a-z0-9]+(?:[._/-][a-z0-9]+)*|[\u0621-\u064a\u067e\u0686\u0698\u06a9\u06af\u06cc0-9]+",
    re.IGNORECASE,
)

PERSIAN_ENGLISH_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        # Common Persian function, question & conversational filler words
        "و", "در", "به", "از", "که", "این", "را", "با", "است", "برای", "ان", "یک",
        "خود", "تا", "کرد", "بر", "هم", "شد", "بود", "های", "ها", "می", "شود", "شده",
        "یا", "اما", "ولی", "اگر", "نیز", "پس", "هر", "چه", "چرا", "چطور", "چگونه",
        "کدام", "ایا", "من", "تو", "او", "ما", "شما", "انها", "دارد", "دارند", "هست",
        "نیست", "باید", "توان", "کند", "کنند", "کردن", "باشند", "باشد", "روی", "توسط",
        "چیست", "چقدر", "چند", "کجا", "کی", "استفاده", "مورد", "درباره", "مربوط",
        "لطفا", "لطفاً", "بگو", "بده", "توضیح", "نحوه", "می‌شود", "می‌کند", "می‌توان",
        "میشود", "میکند", "میتوان", "دیگر", "بین", "فقط", "همه", "بیشتر", "کمتر",
        # Common English stopwords
        "the", "a", "an", "and", "or", "in", "on", "of", "to", "for", "is", "are",
        "was", "were", "be", "been", "with", "by", "as", "at", "from", "that", "this",
        "it", "its", "not", "but", "if", "how", "what", "why", "which", "who", "do",
        "does", "did", "can", "could", "should", "would", "have", "has", "had", "about",
        "using", "use", "used", "please", "explain",
    }
)

# Lightweight Persian plural/possessive suffix normalization for search recall only
_FA_SUFFIXES: Final[tuple[str, ...]] = ("هایی", "های", "ها", "ترین", "تر")


def normalize_for_persian_search(text: str) -> str:
    """Normalize text exclusively for search indexing & querying (preserves display text elsewhere)."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = _DIACRITICS_TATWEEL_RE.sub("", s)
    s = s.translate(_SEARCH_CHAR_MAP)
    s = s.lower()
    return s


def _light_persian_stem(token: str) -> str:
    """Apply conservative Persian suffix trimming (only when stem keeps >= 3 chars)."""
    for suffix in _FA_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def tokenize_persian_search(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Tokenize Persian + English + technical identifiers cleanly for BM25.

    Handles ZWNJ compounds by emitting BOTH split sub-tokens (`هوش`, `مصنوعی`) AND
    the joined form (`هوشمصنوعی`) when ZWNJ appears inside a word, plus sub-parts of
    hyphenated/slashed identifiers (`bge-m3` -> `bge-m3`, `bge`, `m3`).
    """
    norm = normalize_for_persian_search(text)
    if not norm:
        return []

    tokens: list[str] = []
    # Extract ZWNJ-joined compounds before replacing ZWNJ with space
    for raw_word in re.findall(r"[\u0621-\u064a\u067e\u0686\u0698\u06a9\u06af\u06cc]+\u200c[\u0621-\u064a\u067e\u0686\u0698\u06a9\u06af\u06cc]+", norm):
        parts = [p for p in raw_word.split("\u200c") if p]
        if len(parts) >= 2 and parts[0] != "می" and parts[-1] not in {"ها", "های", "هایی", "تر", "ترین"}:
            tokens.append("".join(parts))

    spaced = norm.replace("\u200c", " ").replace("\u200d", " ")
    for tok in _TOKEN_RE.findall(spaced):
        if len(tok) <= 1 and not tok.isdigit():
            continue
        stemmed = _light_persian_stem(tok)
        if drop_stopwords and (tok in PERSIAN_ENGLISH_STOPWORDS or stemmed in PERSIAN_ENGLISH_STOPWORDS):
            continue
        tokens.append(stemmed)
        # Also split technical identifiers like `BAAI/bge-m3` or `rag_search` into components
        if any(sep in tok for sep in ("/", "-", "_", ".")):
            for part in re.split(r"[/\-_.]", tok):
                if len(part) >= 2 and (not drop_stopwords or part not in PERSIAN_ENGLISH_STOPWORDS):
                    tokens.append(part)

    # Fallback if ALL query tokens were stopwords (e.g. a very short query)
    if not tokens and drop_stopwords:
        return tokenize_persian_search(text, drop_stopwords=False)

    return tokens


def _char_trigrams(word: str) -> set[str]:
    padded = f"^{word}$"
    if len(padded) < 3:
        return {padded}
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


class PersianBM25Index:
    """Pure-Python Okapi BM25+ lexical index tailored for Persian & bilingual corpora."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75, enable_typo_rescue: bool = True) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.enable_typo_rescue = enable_typo_rescue

        self._doc_ids: list[str] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        self._df: Counter[str] = Counter()
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._vocab_trigrams: dict[str, set[str]] = {}

    def build(self, items: list[tuple[str, str]]) -> None:
        """Build BM25+ inverted index from `(chunk_id, indexed_text)` pairs."""
        self._doc_ids = []
        self._doc_lens = []
        self._df = Counter()
        self._postings = {}
        self._vocab_trigrams = {}

        total_len = 0
        for doc_idx, (chunk_id, text) in enumerate(items):
            toks = tokenize_persian_search(text)
            self._doc_ids.append(chunk_id)
            self._doc_lens.append(len(toks))
            total_len += len(toks)

            tf = Counter(toks)
            for term, freq in tf.items():
                self._df[term] += 1
                self._postings.setdefault(term, []).append((doc_idx, freq))

        n_docs = len(self._doc_ids)
        self._avgdl = (total_len / n_docs) if n_docs else 1.0

        if self.enable_typo_rescue:
            for term in self._df:
                if len(term) >= 3:
                    self._vocab_trigrams[term] = _char_trigrams(term)

    def _idf(self, term: str) -> float:
        n_docs = len(self._doc_ids)
        df = self._df.get(term, 0)
        if n_docs == 0 or df == 0:
            return 0.0
        # Strictly positive BM25+ IDF (never negative even on 2-document personal KBs!)
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def _rescue_oov_term(self, term: str, *, min_jaccard: float = 0.50) -> str | None:
        if not self.enable_typo_rescue or len(term) < 4 or not self._vocab_trigrams:
            return None
        q_tri = _char_trigrams(term)
        best_term: str | None = None
        best_sim = min_jaccard
        for cand, c_tri in self._vocab_trigrams.items():
            # Fast length pre-filter
            if abs(len(cand) - len(term)) > 2:
                continue
            inter = len(q_tri & c_tri)
            if inter == 0:
                continue
            sim = inter / len(q_tri | c_tri)
            if sim > best_sim:
                best_sim = sim
                best_term = cand
        return best_term

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        allowed_chunk_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Score corpus chunks with BM25+ and return top `(chunk_id, score)` sorted descending."""
        if not self._doc_ids or top_k <= 0:
            return []

        raw_terms = tokenize_persian_search(query)
        if not raw_terms:
            return []

        resolved_terms: list[tuple[str, float]] = []
        for term in raw_terms:
            if term in self._postings:
                resolved_terms.append((term, 1.0))
            else:
                rescued = self._rescue_oov_term(term)
                if rescued is not None:
                    # Slight weight discount (0.75) for fuzzy typo match vs exact term
                    resolved_terms.append((rescued, 0.75))

        if not resolved_terms:
            return []

        scores: dict[int, float] = {}
        avgdl = max(self._avgdl, 1.0)
        for term, term_weight in resolved_terms:
            idf = self._idf(term) * term_weight
            for doc_idx, tf in self._postings.get(term, []):
                if allowed_chunk_ids is not None and self._doc_ids[doc_idx] not in allowed_chunk_ids:
                    continue
                dl = self._doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * ((tf * (self.k1 + 1.0)) / denom)

        ranked = sorted(
            ((self._doc_ids[idx], score) for idx, score in scores.items() if score > 0.0),
            key=lambda x: (-x[1], x[0]),
        )
        return ranked[:top_k]
