"""CLI for AAIP Phase 4 Multi-Engine Web Meta-Search.

Usage:
    PYTHONPATH=src python3 -m aaip.web.web_cli search \
        --query "پایتون زبان برنامه‌نویسی" \
        --engines wikipedia duckduckgo \
        --max-results 4
"""

from __future__ import annotations

import argparse
import asyncio
import json

from aaip.web.meta_search import MetaSearchConfig, MultiEngineMetaSearch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AAIP Phase 4 Multi-Engine Web Meta-Search CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search", help="Run parallel multi-engine web search.")
    p_search.add_argument("--query", type=str, required=True)
    p_search.add_argument("--engines", nargs="*", default=None)
    p_search.add_argument("--recency-days", type=int, default=None)
    p_search.add_argument("--max-results", type=int, default=5)
    p_search.add_argument("--enrich-top-k", type=int, default=0)
    p_search.add_argument("--timeout", type=float, default=8.0)

    args = parser.parse_args(argv)
    if args.cmd == "search":
        engine = MultiEngineMetaSearch(
            config=MetaSearchConfig(
                per_engine_timeout=args.timeout,
                enrich_top_k=args.enrich_top_k,
            )
        )
        result = asyncio.run(
            engine.search(
                args.query,
                engines=args.engines,
                recency_days=args.recency_days,
                max_results=args.max_results,
            )
        )
        print(json.dumps(result.to_tool_payload(), ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
