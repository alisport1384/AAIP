"""Deep Hybrid Persian RAG Engine for AAIP (Phase 3).

Architecture:
1. Dual Index over identical structure-aware Persian chunks:
   - Sparse lexical index: `PersianBM25Index` (ZWNJ-aware, positive BM25+ IDF, typo rescue)
   - Dense semantic index: Pluggable `BgeM3Embedder` (`BAAI/bge-m3`) or offline `HashedNgramEmbedder`
2. Hybrid Fusion: Weighted Reciprocal Rank Fusion (RRF, `k=60`).
3. Cross-Encoder Reranking: `BgeCrossEncoderReranker` (`BAAI/bge-reranker-v2-m3`) or `LexicalCrossReranker`.
4. MMR Diversity Selection: suppresses near-duplicate chunks so context budget stays rich.
5. Multi-Hop Deep Retrieval (`hops=1..3`):
   - Decomposes multi-part Persian/English queries when needed.
   - Extracts salient bridge entities/terms/document references from Hop-1 hits (absent
     from the original query) to execute targeted Hop-2..3 lookups without duplicate loops.
6. RAG Security Guard: neutralizes untrusted prompt-injection control tokens (`<|im_start|>`,
   `<|im_end|>`, `<tool_call>`, `<tool_response>`) inside retrieved document snippets.
7. Exact Phase-2 `rag_search` Tool Contract: outputs `[RAG-1]`, `[RAG-2]`, ..., with an
   explicit `sufficient_evidence` flag and low-confidence filtering so AAIP refuses
   cleanly when the local KB lacks evidence.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from aaip.rag.chunker import ChunkingConfig, DocumentChunk, chunk_document
from aaip.rag.embeddings import (
    Embedder,
    HashedNgramEmbedder,
    LexicalCrossReranker,
    Reranker,
)
from aaip.rag.loaders import LoadedDocument, load_directory, load_document
from aaip.rag.persian_bm25 import (
    PERSIAN_ENGLISH_STOPWORDS,
    PersianBM25Index,
    tokenize_persian_search,
)

# Control tokens that untrusted documents MUST NOT inject into AAIP's prompt/tool loop
_CONTROL_TOKEN_RE = re.compile(
    r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|</?tool_call>|</?tool_response>)",
    re.IGNORECASE,
)

# Multi-question / multi-clause Persian & English decomposition splitter
_QUERY_CLAUSE_SPLIT_RE = re.compile(r"(?:[؟\?]\s+|\s+و\s+همچنین\s+|\s+همچنین\s+|;\s+)")


def sanitize_rag_chunk_text(text: str) -> tuple[str, bool]:
    """Neutralize ChatML / Qwen tool control markers inside untrusted document chunks.

    Returns `(sanitized_text, injection_detected)`.
    """
    if not text:
        return "", False
    detected = bool(_CONTROL_TOKEN_RE.search(text))
    if not detected:
        return text, False
    sanitized = _CONTROL_TOKEN_RE.sub(lambda m: f"[ESCAPED:{m.group(0)[1:-1]}]", text)
    return sanitized, True


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Combine multiple ranked `(chunk_id, score)` lists via weighted RRF (`k=60`)."""
    if not ranked_lists:
        return []
    w_list = weights if weights is not None else [1.0] * len(ranked_lists)
    if len(w_list) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length.")

    fused: dict[str, float] = {}
    for rlist, weight in zip(ranked_lists, w_list):
        if weight <= 0:
            continue
        seen_in_list: set[str] = set()
        rank = 0
        for cid, _score in rlist:
            if cid in seen_in_list:
                continue
            seen_in_list.add(cid)
            rank += 1
            fused[cid] = fused.get(cid, 0.0) + weight * (1.0 / (k + rank))

    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


def _dot_product(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class RAGConfig:
    """Runtime hyperparameters for AAIP Deep Hybrid Persian RAG."""

    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    rrf_k: int = 60
    bm25_weight: float = 1.0
    dense_weight: float = 1.0
    candidate_multiplier: int = 4
    min_rerank_score: float = 0.20
    mmr_lambda: float = 0.78          # Higher = more relevance, lower = more diversity
    mmr_max_similarity: float = 0.92  # Suppress near-duplicate passages
    enable_injection_guard: bool = True
    max_hops_cap: int = 3


@dataclass
class RAGHit:
    """One ranked evidence hit mapped directly to Phase-2 `[RAG-N]` citation format."""

    citation_id: str      # "RAG-1", "RAG-2", ...
    chunk_id: str
    source: str
    heading: str
    score: float
    hop: int
    text: str
    doc_type: str
    language: str
    injection_sanitized: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_tool_hit(self) -> dict[str, Any]:
        return {
            "id": self.citation_id,
            "source": self.source,
            "heading": self.heading,
            "score": round(self.score, 4),
            "hop": self.hop,
            "text": self.text,
            "doc_type": self.doc_type,
            "language": self.language,
        }


@dataclass
class RAGSearchResult:
    """Full structured output of a single-hop or multi-hop Deep Hybrid RAG query."""

    query: str
    hops_executed: int
    hop_queries: list[str]
    hits: list[RAGHit]
    sufficient_evidence: bool

    def to_tool_payload(self) -> dict[str, Any]:
        """Serialize directly into the exact JSON payload expected by AAIP's `rag_search` tool."""
        return {
            "status": "ok",
            "query": self.query,
            "hops_executed": self.hops_executed,
            "hop_queries": self.hop_queries,
            "sufficient_evidence": self.sufficient_evidence,
            "hits": [h.to_tool_hit() for h in self.hits],
        }


def _decompose_query(query: str) -> list[str]:
    """Split a multi-question Persian/English query into clean sub-queries (max 3)."""
    clauses = [c.strip(" ؟?;،,") for c in _QUERY_CLAUSE_SPLIT_RE.split(query.strip()) if c.strip()]
    # Only treat as multi-clause if every piece has meaningful content (>= 12 chars)
    meaningful = [c for c in clauses if len(c) >= 12]
    if len(meaningful) >= 2:
        return meaningful[:3]
    return [query.strip()]


def _extract_bridge_terms(
    original_query: str,
    hop_hits: list[tuple[DocumentChunk, float]],
    *,
    max_terms: int = 6,
) -> list[str]:
    """Extract salient bridge tokens/entities/references from Hop-1 hits absent in original query.

    Enables deterministic multi-hop traversal (e.g. Hop 1 mentions `bge-reranker-v2-m3` or
    `ماده ۲۱` or `FaMTEB` -> Hop 2 follows those bridge terms into the linked document).
    """
    orig_tokens = set(tokenize_persian_search(original_query))
    term_weights: Counter[str] = Counter()

    for chunk, score in hop_hits[:3]:
        # Boost capitalized/technical tokens, document identifiers, and domain nouns
        for raw_id in re.findall(r"\b[A-Za-z][A-Za-z0-9._/-]{2,}\b", chunk.text):
            low = raw_id.lower()
            if low not in orig_tokens and low not in PERSIAN_ENGLISH_STOPWORDS and len(low) >= 3:
                term_weights[raw_id] += 2.2 * max(score, 0.2)

        for tok in tokenize_persian_search(chunk.text):
            if tok in orig_tokens or tok in PERSIAN_ENGLISH_STOPWORDS or len(tok) < 3:
                continue
            if tok.isdigit() and len(tok) < 2:
                continue
            term_weights[tok] += 1.0 * max(score, 0.2)

    if not term_weights:
        return []
    return [term for term, _ in term_weights.most_common(max_terms)]


class DeepHybridRAGEngine:
    """AAIP Phase 3 Deep Hybrid Persian RAG Engine (BM25 + Dense + RRF + Rerank + Multi-Hop)."""

    def __init__(
        self,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        config: RAGConfig | None = None,
        query_expander: Callable[[str, list[str]], str | None] | None = None,
    ) -> None:
        self.cfg = config or RAGConfig()
        self.embedder: Embedder = embedder or HashedNgramEmbedder()
        self.reranker: Reranker = reranker or LexicalCrossReranker()
        self._query_expander = query_expander

        self._chunks: list[DocumentChunk] = []
        self._chunk_by_id: dict[str, DocumentChunk] = {}
        self._vectors: dict[str, list[float]] = {}
        self._doc_hashes: set[str] = set()
        self._bm25 = PersianBM25Index()

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    def _rebuild_bm25(self) -> None:
        self._bm25.build([(c.chunk_id, c.indexed_text) for c in self._chunks])

    def add_documents(self, documents: list[LoadedDocument]) -> dict[str, int]:
        """Chunk, embed, and index `LoadedDocument`s with SHA-256 document deduplication."""
        added_docs = 0
        skipped_dups = 0
        new_chunks: list[DocumentChunk] = []

        for doc in documents:
            if not doc.text.strip():
                continue
            if doc.content_hash in self._doc_hashes:
                skipped_dups += 1
                continue
            doc_chunks = chunk_document(doc, self.cfg.chunking)
            if not doc_chunks:
                continue
            self._doc_hashes.add(doc.content_hash)
            new_chunks.extend(doc_chunks)
            added_docs += 1

        if new_chunks:
            vecs = self.embedder.embed_texts([c.indexed_text for c in new_chunks])
            for chunk, vec in zip(new_chunks, vecs):
                self._chunks.append(chunk)
                self._chunk_by_id[chunk.chunk_id] = chunk
                self._vectors[chunk.chunk_id] = vec
            self._rebuild_bm25()

        return {
            "added_docs": added_docs,
            "skipped_duplicates": skipped_dups,
            "added_chunks": len(new_chunks),
            "total_chunks": len(self._chunks),
        }

    def add_text(
        self,
        text: str,
        *,
        source: str,
        title: str | None = None,
        doc_type: str = "txt",
        language: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, int]:
        """Convenience API to index raw Persian/English text directly in memory."""
        import hashlib

        from aaip.data.persian_cleaner import normalize_persian_text
        from aaip.rag.loaders import detect_document_language

        clean = normalize_persian_text(text)
        content_hash = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        doc_id = hashlib.sha256(f"{source}:{content_hash[:16]}".encode("utf-8")).hexdigest()[:16]
        lang = language or detect_document_language(clean)
        meta = dict(metadata or {})
        meta.update({"source": source, "doc_type": doc_type, "language": lang})
        doc = LoadedDocument(
            doc_id=doc_id,
            source=source,
            title=title or source,
            text=clean,
            doc_type=doc_type,
            language=lang,
            content_hash=content_hash,
            metadata=meta,
        )
        return self.add_documents([doc])

    def ingest_file(self, path: str | Path) -> dict[str, int]:
        return self.add_documents([load_document(path)])

    def ingest_directory(self, root_dir: str | Path, *, recursive: bool = True) -> dict[str, int]:
        docs = load_directory(root_dir, recursive=recursive)
        return self.add_documents(docs)

    def _filter_chunk_ids(self, filters: dict[str, Any] | None) -> set[str] | None:
        if not filters:
            return None
        allowed: set[str] = set()
        for chunk in self._chunks:
            match = True
            for key, expected in filters.items():
                if key == "doc_type":
                    actual = chunk.doc_type
                elif key == "language":
                    actual = chunk.language
                elif key == "source":
                    actual = chunk.source
                else:
                    actual = chunk.metadata.get(key)
                if isinstance(expected, str) and isinstance(actual, str):
                    if key == "source":
                        if expected.lower() not in actual.lower():
                            match = False
                            break
                    elif actual.lower() != expected.lower():
                        match = False
                        break
                elif actual != expected:
                    match = False
                    break
            if match:
                allowed.add(chunk.chunk_id)
        return allowed

    def _dense_search(
        self,
        query: str,
        *,
        top_k: int,
        allowed_chunk_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        q_vec = self.embedder.embed_query(query)
        if not q_vec or all(v == 0.0 for v in q_vec):
            return []
        scored: list[tuple[str, float]] = []
        for chunk in self._chunks:
            cid = chunk.chunk_id
            if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                continue
            vec = self._vectors.get(cid)
            if not vec:
                continue
            sim = _dot_product(q_vec, vec)
            if sim > 0.0:
                scored.append((cid, sim))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]

    def _single_hop_candidates(
        self,
        query: str,
        *,
        candidate_k: int,
        allowed_chunk_ids: set[str] | None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Run BM25 + Dense + RRF + Cross-Reranker for one query string."""
        bm25_hits = self._bm25.search(
            query, top_k=candidate_k, allowed_chunk_ids=allowed_chunk_ids
        )
        dense_hits = self._dense_search(
            query, top_k=candidate_k, allowed_chunk_ids=allowed_chunk_ids
        )
        fused = reciprocal_rank_fusion(
            [bm25_hits, dense_hits],
            k=self.cfg.rrf_k,
            weights=[self.cfg.bm25_weight, self.cfg.dense_weight],
        )[:candidate_k]

        if not fused:
            return []

        cand_chunks = [self._chunk_by_id[cid] for cid, _ in fused if cid in self._chunk_by_id]
        rerank_scores = self.reranker.score_pairs(
            query, [c.indexed_text for c in cand_chunks]
        )

        # Combine calibrated reranker score with dense cosine tie-breaker for smooth ordering
        dense_map = dict(dense_hits)
        combined: list[tuple[DocumentChunk, float]] = []
        for chunk, r_score in zip(cand_chunks, rerank_scores):
            d_sim = max(0.0, dense_map.get(chunk.chunk_id, 0.0))
            final_score = round(0.80 * float(r_score) + 0.20 * min(1.0, d_sim), 4)
            combined.append((chunk, final_score))

        combined.sort(key=lambda x: (-x[1], x[0].chunk_id))
        return combined

    def _select_with_mmr(
        self,
        candidates: list[tuple[DocumentChunk, float, int]],
        *,
        top_k: int,
    ) -> list[tuple[DocumentChunk, float, int]]:
        """Maximal Marginal Relevance (MMR) selection with normalized relevance scaling."""
        if not candidates or top_k <= 0:
            return []

        pool = list(candidates)
        max_rel = max((c[1] for c in pool), default=1.0) or 1.0
        selected: list[tuple[DocumentChunk, float, int]] = []
        lam = self.cfg.mmr_lambda

        while pool and len(selected) < top_k:
            best_idx = 0
            best_mmr = -1e9
            for idx, (chunk, rel, _hop) in enumerate(pool):
                norm_rel = rel / max_rel
                vec = self._vectors.get(chunk.chunk_id)
                max_sim = 0.0
                if vec and selected:
                    for sel_chunk, _, _ in selected:
                        sel_vec = self._vectors.get(sel_chunk.chunk_id)
                        if sel_vec:
                            max_sim = max(max_sim, _dot_product(vec, sel_vec))
                # Hard suppress near-identical duplicates when other candidates remain
                if max_sim >= self.cfg.mmr_max_similarity and len(pool) > 1:
                    mmr_score = -1.0
                else:
                    mmr_score = lam * norm_rel - (1.0 - lam) * max_sim
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx

            chosen = pool.pop(best_idx)
            # Skip near-exact duplicate if already covered by a selected chunk
            if selected:
                chosen_vec = self._vectors.get(chosen[0].chunk_id)
                if chosen_vec and any(
                    _dot_product(chosen_vec, self._vectors.get(sc.chunk_id, []))
                    >= self.cfg.mmr_max_similarity
                    for sc, _, _ in selected
                ):
                    continue
            selected.append(chosen)

        return selected

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        hops: int = 1,
        filters: dict[str, Any] | None = None,
    ) -> RAGSearchResult:
        """Execute single-hop or multi-hop Deep Hybrid Persian RAG retrieval."""
        clean_query = (query or "").strip()
        bounded_hops = max(1, min(int(hops), self.cfg.max_hops_cap))
        bounded_top_k = max(1, min(int(top_k), 20))

        if not clean_query or not self._chunks:
            return RAGSearchResult(
                query=clean_query,
                hops_executed=1,
                hop_queries=[clean_query] if clean_query else [],
                hits=[],
                sufficient_evidence=False,
            )

        allowed_ids = self._filter_chunk_ids(filters)
        if allowed_ids is not None and not allowed_ids:
            return RAGSearchResult(
                query=clean_query,
                hops_executed=1,
                hop_queries=[clean_query],
                hits=[],
                sufficient_evidence=False,
            )

        candidate_k = max(bounded_top_k * self.cfg.candidate_multiplier, 12)
        collected: dict[str, tuple[DocumentChunk, float, int]] = {}
        hop_queries: list[str] = []
        hops_executed = 0

        # Hop 1: Retrieve over full query (+ decomposed sub-queries for multi-part questions)
        sub_queries = _decompose_query(clean_query)
        hop1_queries = [clean_query] if len(sub_queries) == 1 else [clean_query] + sub_queries
        hop1_results: list[tuple[DocumentChunk, float]] = []

        for sq in hop1_queries:
            hop_queries.append(sq)
            for chunk, score in self._single_hop_candidates(
                sq, candidate_k=candidate_k, allowed_chunk_ids=allowed_ids
            ):
                hop1_results.append((chunk, score))
                prev = collected.get(chunk.chunk_id)
                if prev is None or score > prev[1]:
                    collected[chunk.chunk_id] = (chunk, score, 1)
        hops_executed = 1

        # Hop 2..N: Iterative bridge-entity expansion (tracks seen_chunk_ids, stops early if dry)
        latest_hop_chunks = sorted(
            [(c, s) for c, s, _ in collected.values() if s >= self.cfg.min_rerank_score],
            key=lambda x: -x[1],
        )
        for hop_num in range(2, bounded_hops + 1):
            if not latest_hop_chunks:
                break

            next_query: str | None = None
            if self._query_expander is not None:
                next_query = self._query_expander(
                    clean_query, [c.text for c, _ in latest_hop_chunks[:3]]
                )
            if not next_query:
                bridge_terms = _extract_bridge_terms(clean_query, latest_hop_chunks, max_terms=6)
                if not bridge_terms:
                    break
                next_query = " ".join(bridge_terms)

            hop_queries.append(next_query)
            hops_executed = hop_num

            # Exclude already-collected chunks from follow-up hop to force genuine multi-hop discovery!
            seen_ids = set(collected.keys())
            hop_allowed = (
                (allowed_ids - seen_ids)
                if allowed_ids is not None
                else ({c.chunk_id for c in self._chunks} - seen_ids)
            )
            if not hop_allowed:
                break

            new_hits = self._single_hop_candidates(
                next_query, candidate_k=candidate_k, allowed_chunk_ids=hop_allowed
            )
            meaningful_new: list[tuple[DocumentChunk, float]] = []
            for chunk, score in new_hits:
                if score >= self.cfg.min_rerank_score:
                    # Slight hop discount (0.94) so direct Hop-1 hits stay ranked above secondary hops
                    adj_score = round(score * (0.94 ** (hop_num - 1)), 4)
                    collected[chunk.chunk_id] = (chunk, adj_score, hop_num)
                    meaningful_new.append((chunk, adj_score))

            if not meaningful_new:
                break
            latest_hop_chunks = meaningful_new

        # Low-confidence gate: filter weak hits so AAIP refuses instead of hallucinating!
        passing = [
            entry for entry in collected.values() if entry[1] >= self.cfg.min_rerank_score
        ]
        passing.sort(key=lambda x: (-x[1], x[2], x[0].chunk_id))

        final_selected = self._select_with_mmr(passing, top_k=bounded_top_k)
        # Keep final citations ordered monotonically by relevance score (RAG-1 highest)
        final_selected.sort(key=lambda x: (-x[1], x[2], x[0].chunk_id))

        hits: list[RAGHit] = []
        for idx, (chunk, score, hop_num) in enumerate(final_selected, start=1):
            if self.cfg.enable_injection_guard:
                safe_text, was_sanitized = sanitize_rag_chunk_text(chunk.text)
            else:
                safe_text, was_sanitized = chunk.text, False

            hits.append(
                RAGHit(
                    citation_id=f"RAG-{idx}",
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    heading=chunk.heading,
                    score=score,
                    hop=hop_num,
                    text=safe_text,
                    doc_type=chunk.doc_type,
                    language=chunk.language,
                    injection_sanitized=was_sanitized,
                    metadata=dict(chunk.metadata),
                )
            )

        return RAGSearchResult(
            query=clean_query,
            hops_executed=hops_executed,
            hop_queries=hop_queries,
            hits=hits,
            sufficient_evidence=len(hits) > 0,
        )

    def as_tool_response(
        self,
        query: str,
        *,
        top_k: int = 5,
        hops: int = 1,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute `rag_search` matching the exact Phase-2 tool contract."""
        return self.search(query, top_k=top_k, hops=hops, filters=filters).to_tool_payload()

    def save(self, index_dir: str | Path) -> Path:
        """Persist chunks, dense vectors, doc hashes, and embedder version atomically."""
        root = Path(index_dir)
        root.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": "aaip-rag-v1",
            "embedder_id": self.embedder.embedder_id,
            "dimension": self.embedder.dimension,
            "doc_hashes": sorted(self._doc_hashes),
            "chunks": [c.to_dict() for c in self._chunks],
            "vectors": self._vectors,
            "config": asdict(self.cfg),
        }
        target = root / "rag_index.json"
        tmp = root / "rag_index.json.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
        return target

    @classmethod
    def load(
        cls,
        index_dir: str | Path,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> DeepHybridRAGEngine:
        """Load a persisted RAG index, verifying embedder compatibility to prevent vector mismatch."""
        target = Path(index_dir) / "rag_index.json"
        if not target.exists():
            raise FileNotFoundError(f"RAG index not found: {target}")
        data = json.loads(target.read_text(encoding="utf-8"))

        saved_embedder_id = str(data.get("embedder_id", ""))
        chosen_embedder = embedder or HashedNgramEmbedder(dimension=int(data.get("dimension", 384)))
        if saved_embedder_id and chosen_embedder.embedder_id != saved_embedder_id:
            raise ValueError(
                f"Embedder mismatch! Index was built with {saved_embedder_id!r}, "
                f"but caller passed {chosen_embedder.embedder_id!r}. Re-index required."
            )

        cfg_raw = data.get("config") or {}
        chunk_cfg = ChunkingConfig(**(cfg_raw.get("chunking") or {}))
        rag_cfg = RAGConfig(
            chunking=chunk_cfg,
            rrf_k=int(cfg_raw.get("rrf_k", 60)),
            bm25_weight=float(cfg_raw.get("bm25_weight", 1.0)),
            dense_weight=float(cfg_raw.get("dense_weight", 1.0)),
            candidate_multiplier=int(cfg_raw.get("candidate_multiplier", 4)),
            min_rerank_score=float(cfg_raw.get("min_rerank_score", 0.20)),
            mmr_lambda=float(cfg_raw.get("mmr_lambda", 0.78)),
            mmr_max_similarity=float(cfg_raw.get("mmr_max_similarity", 0.92)),
            enable_injection_guard=bool(cfg_raw.get("enable_injection_guard", True)),
            max_hops_cap=int(cfg_raw.get("max_hops_cap", 3)),
        )

        engine = cls(embedder=chosen_embedder, reranker=reranker, config=rag_cfg)
        engine._doc_hashes = set(data.get("doc_hashes") or [])
        engine._chunks = [DocumentChunk.from_dict(c) for c in data.get("chunks") or []]
        engine._chunk_by_id = {c.chunk_id: c for c in engine._chunks}
        engine._vectors = {k: [float(x) for x in v] for k, v in (data.get("vectors") or {}).items()}
        engine._rebuild_bm25()
        return engine
