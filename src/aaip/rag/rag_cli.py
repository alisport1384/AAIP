"""CLI for AAIP Phase 3 Deep Hybrid Persian RAG indexing & multi-hop search.

Usage:
    # Index AAIP's own docs/ folder and persist the local RAG index
    PYTHONPATH=src python3 -m aaip.rag.rag_cli index --input-dir docs --index-dir outputs/rag_index

    # Query with multi-hop Deep Hybrid RAG (returns exact Phase-2 `rag_search` JSON!)
    PYTHONPATH=src python3 -m aaip.rag.rag_cli query \
        --index-dir outputs/rag_index \
        --query "چرا استفاده از bf16 روی کارت گرافیک T4 ممنوع است؟" \
        --top-k 4 --hops 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aaip.rag.embeddings import (
    BgeCrossEncoderReranker,
    BgeM3Embedder,
    HashedNgramEmbedder,
    LexicalCrossReranker,
)
from aaip.rag.engine import DeepHybridRAGEngine


def _build_backends(use_bge: bool) -> tuple[object, object]:
    if use_bge:
        return BgeM3Embedder(), BgeCrossEncoderReranker()
    return HashedNgramEmbedder(), LexicalCrossReranker()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AAIP Phase 3 Deep Hybrid Persian RAG CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Ingest a directory of Persian/bilingual docs.")
    p_idx.add_argument("--input-dir", type=str, required=True)
    p_idx.add_argument("--index-dir", type=str, default="outputs/rag_index")
    p_idx.add_argument(
        "--bge",
        action="store_true",
        help="Use production BAAI/bge-m3 + BAAI/bge-reranker-v2-m3 (requires sentence-transformers).",
    )

    p_q = sub.add_parser("query", help="Run single-hop or multi-hop Deep Hybrid RAG search.")
    p_q.add_argument("--index-dir", type=str, default="outputs/rag_index")
    p_q.add_argument("--query", type=str, required=True)
    p_q.add_argument("--top-k", type=int, default=5)
    p_q.add_argument("--hops", type=int, default=1)
    p_q.add_argument("--doc-type", type=str, default=None)
    p_q.add_argument("--language", type=str, default=None)
    p_q.add_argument("--bge", action="store_true")

    args = parser.parse_args(argv)
    embedder, reranker = _build_backends(bool(args.bge))

    if args.cmd == "index":
        engine = DeepHybridRAGEngine(embedder=embedder, reranker=reranker)
        stats = engine.ingest_directory(Path(args.input_dir))
        saved_path = engine.save(Path(args.index_dir))
        print(json.dumps({"saved_to": str(saved_path), **stats}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "query":
        engine = DeepHybridRAGEngine.load(
            Path(args.index_dir), embedder=embedder, reranker=reranker
        )
        filters = {}
        if args.doc_type:
            filters["doc_type"] = args.doc_type
        if args.language:
            filters["language"] = args.language
        payload = engine.as_tool_response(
            args.query,
            top_k=args.top_k,
            hops=args.hops,
            filters=filters or None,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
