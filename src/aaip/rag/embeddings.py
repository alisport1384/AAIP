"""Pluggable Dense Embedders and Cross-Encoder Rerankers for AAIP Deep Hybrid RAG.

Production stack (FaMTEB 2025 top Persian/RTL recommendation):
- `BgeM3Embedder` (`BAAI/bge-m3`, 1024-dim multilingual dense embeddings)
- `BgeCrossEncoderReranker` (`BAAI/bge-reranker-v2-m3`, calibrated via sigmoid to [0, 1])

Zero-GPU / Offline / CI stack (zero external downloads, deterministic):
- `HashedNgramEmbedder` (L2-normalized Persian+English word + char-3gram hashed dense vectors)
- `LexicalCrossReranker` (query-term coverage + adjacent-bigram proximity + heading boost in [0, 1])
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol, Sequence

from aaip.rag.persian_bm25 import tokenize_persian_search


class Embedder(Protocol):
    """Protocol for dense vector embedders."""

    @property
    def embedder_id(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class Reranker(Protocol):
    """Protocol for query-passage cross-rerankers returning calibrated scores in [0, 1]."""

    @property
    def reranker_id(self) -> str: ...

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]: ...


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    inv = 1.0 / norm
    return [v * inv for v in vec]


def _stable_hash_bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    bucket = val % dim
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return bucket, sign


class HashedNgramEmbedder:
    """Fast, offline Persian+English dense feature embedder (word + char-3gram hashing).

    Captures Persian morphological similarity (e.g. `مرخصی` / `مرخصی‌ها` / `مرخصی‌های`)
    via signed character trigrams alongside exact word unigrams and bigrams, with zero
    external model downloads. Suitable for local tests, CI, and CPU-constrained setups.
    """

    def __init__(self, dimension: int = 384) -> None:
        if dimension < 32:
            raise ValueError("dimension must be >= 32")
        self._dim = int(dimension)

    @property
    def embedder_id(self) -> str:
        return f"hashed-ngram-fa-v1:{self._dim}"

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        toks = tokenize_persian_search(text)
        if not toks:
            return vec

        # 1. Word unigrams (strong lexical weight)
        for tok in toks:
            b, s = _stable_hash_bucket(f"w:{tok}", self._dim)
            vec[b] += s * 2.0
            # 2. Character trigrams for Persian morphological & typo resilience
            if len(tok) >= 3:
                padded = f"^{tok}$"
                for i in range(len(padded) - 2):
                    cb, cs = _stable_hash_bucket(f"c:{padded[i:i+3]}", self._dim)
                    vec[cb] += cs * 0.65

        # 3. Adjacent word bigrams for Persian compound phrases (e.g. "ارزش افزوده", "تفکر عمیق")
        for i in range(len(toks) - 1):
            bb, bs = _stable_hash_bucket(f"b:{toks[i]}_{toks[i+1]}", self._dim)
            vec[bb] += bs * 1.4

        return _l2_normalize(vec)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


class BgeM3Embedder:
    """Production multilingual dense embedder backed by `BAAI/bge-m3` (`sentence-transformers`)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        *,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = int(batch_size)
        self._model = None
        self._dim: int | None = None

    @property
    def embedder_id(self) -> str:
        return f"st:{self.model_name}"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "BgeM3Embedder requires `sentence-transformers` (`pip install sentence-transformers`)."
            ) from exc
        self._model = SentenceTransformer(self.model_name, device=self.device)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dimension(self) -> int:
        self._ensure_loaded()
        assert self._dim is not None
        return self._dim

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_loaded()
        assert self._model is not None
        arr = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [row.tolist() for row in arr]

    def embed_query(self, query: str) -> list[float]:
        vecs = self.embed_texts([query])
        return vecs[0] if vecs else []


class LexicalCrossReranker:
    """Fast, offline Persian+English salience-weighted cross-passage reranker calibrated in [0, 1].

    Combines:
    - Salience-weighted query-term recall (technical/alphanumeric identifiers weighted 2.0x)
    - Adjacent query-bigram phrase alignment
    - Heading / title breadcrumb keyword alignment
    - Exact match count saturation bonus (so long natural Persian questions with synonym
      words still score cleanly when 3+ core keywords match, while zero-match stays 0.0).
    """

    @property
    def reranker_id(self) -> str:
        return "lexical-cross-fa-v2"

    @staticmethod
    def _token_weight(tok: str) -> float:
        # Technical/Latin/numeric tokens (e.g., bf16, t4, bge-m3, 26, sepehr99) carry high IR precision
        if any("a" <= ch <= "z" or "0" <= ch <= "9" for ch in tok):
            return 2.0
        return 1.0

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        q_toks = tokenize_persian_search(query)
        if not q_toks:
            return [0.0] * len(passages)

        q_unique = list(dict.fromkeys(q_toks))
        q_weights = {t: self._token_weight(t) for t in q_unique}
        total_q_weight = sum(q_weights.values()) or 1.0
        q_bigrams = {(q_toks[i], q_toks[i + 1]) for i in range(len(q_toks) - 1)}

        scores: list[float] = []
        for passage in passages:
            p_toks = tokenize_persian_search(passage)
            if not p_toks:
                scores.append(0.0)
                continue
            p_set = set(p_toks)
            matched = [t for t in q_unique if t in p_set]
            if not matched:
                scores.append(0.0)
                continue

            matched_weight = sum(q_weights[t] for t in matched)
            weighted_cov = matched_weight / total_q_weight
            # Soft saturation curve: 3+ distinct matched keywords in a natural Persian question
            # indicates strong topic overlap even when extra synonym words exist in the query.
            sat_bonus = min(1.0, matched_weight / 4.5)

            if q_bigrams:
                p_bigrams = {(p_toks[i], p_toks[i + 1]) for i in range(len(p_toks) - 1)}
                bigram_cov = len(q_bigrams & p_bigrams) / len(q_bigrams)
            else:
                bigram_cov = weighted_cov

            # Heading / source context alignment (first line of indexed_text)
            first_line = passage.splitlines()[0] if passage else ""
            head_set = set(tokenize_persian_search(first_line))
            head_cov = (
                sum(q_weights[t] for t in q_unique if t in head_set) / total_q_weight
                if head_set
                else 0.0
            )

            score = (
                0.50 * weighted_cov
                + 0.20 * sat_bonus
                + 0.15 * bigram_cov
                + 0.15 * head_cov
            )
            scores.append(round(min(1.0, max(0.0, score)), 4))
        return scores


def _sigmoid(x: float) -> float:
    # Overflow-safe sigmoid for cross-encoder raw logits
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class BgeCrossEncoderReranker:
    """Production multilingual cross-encoder backed by `BAAI/bge-reranker-v2-m3`."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        *,
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self._model = None

    @property
    def reranker_id(self) -> str:
        return f"ce:{self.model_name}"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "BgeCrossEncoderReranker requires `sentence-transformers`."
            ) from exc
        self._model = CrossEncoder(
            self.model_name,
            device=self.device,
            max_length=self.max_length,
        )

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        self._ensure_loaded()
        assert self._model is not None
        pairs = [(query, p) for p in passages]
        raw_scores = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [round(_sigmoid(float(s)), 4) for s in raw_scores]
