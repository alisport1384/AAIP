"""AAIP Phase 3 — Deep Hybrid Persian RAG Engine (BM25 + Dense BGE-M3 + RRF + Reranker + Multi-Hop)."""

from aaip.rag.chunker import ChunkingConfig, DocumentChunk, chunk_document
from aaip.rag.embeddings import (
    BgeCrossEncoderReranker,
    BgeM3Embedder,
    Embedder,
    HashedNgramEmbedder,
    LexicalCrossReranker,
    Reranker,
)
from aaip.rag.engine import (
    DeepHybridRAGEngine,
    RAGConfig,
    RAGHit,
    RAGSearchResult,
    reciprocal_rank_fusion,
    sanitize_rag_chunk_text,
)
from aaip.rag.loaders import LoadedDocument, load_directory, load_document
from aaip.rag.persian_bm25 import (
    PersianBM25Index,
    normalize_for_persian_search,
    tokenize_persian_search,
)

__all__ = [
    "BgeCrossEncoderReranker",
    "BgeM3Embedder",
    "ChunkingConfig",
    "DeepHybridRAGEngine",
    "DocumentChunk",
    "Embedder",
    "HashedNgramEmbedder",
    "LexicalCrossReranker",
    "LoadedDocument",
    "PersianBM25Index",
    "RAGConfig",
    "RAGHit",
    "RAGSearchResult",
    "Reranker",
    "chunk_document",
    "load_directory",
    "load_document",
    "normalize_for_persian_search",
    "reciprocal_rank_fusion",
    "sanitize_rag_chunk_text",
    "tokenize_persian_search",
]
