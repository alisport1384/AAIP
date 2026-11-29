"""Unified AAIP Tool Runtime Dispatcher wiring all 4 Phase-2 core tools.

Connects:
1. `rag_search`      -> Phase 3 `DeepHybridRAGEngine`
2. `web_search`      -> Phase 4 `MultiEngineMetaSearch`
3. `reconcile_facts` -> Phase 5 `InformationReconciler`
4. `calculate`       -> Phase 5 `SafeCalculator` (AST/SymPy Sandbox)

Validates every incoming `<tool_call>` via `validate_tool_call(..., strict=False)`
(runtime lenient recovery for small 0.5B models while strictly enforcing bounds & types)
and always returns a structured JSON-serializable tool response dict.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from aaip.rag.engine import DeepHybridRAGEngine
from aaip.reconciler.engine import InformationReconciler
from aaip.tools.calculator import calculate
from aaip.tools.schemas import validate_tool_call
from aaip.web.meta_search import MultiEngineMetaSearch


class AAIPToolDispatcher:
    """Executes validated AAIP tool calls across RAG, Web Meta-Search, Reconciliation & Calculator."""

    def __init__(
        self,
        *,
        rag_engine: DeepHybridRAGEngine | None = None,
        web_engine: MultiEngineMetaSearch | None = None,
        reconciler: InformationReconciler | None = None,
        strict_validation: bool = False,
    ) -> None:
        self.rag_engine = rag_engine or DeepHybridRAGEngine()
        self.web_engine = web_engine or MultiEngineMetaSearch()
        self.reconciler = reconciler or InformationReconciler()
        self.strict_validation = strict_validation

    async def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate and execute one AAIP tool call asynchronously."""
        validation = validate_tool_call(name, arguments, strict=self.strict_validation)
        if not validation.is_valid or validation.canonical_name is None:
            return {
                "status": "error",
                "error_code": "invalid_tool_arguments",
                "tool": name,
                "errors": validation.errors,
            }

        tool_name = validation.canonical_name
        args = validation.normalized_arguments

        if tool_name == "rag_search":
            return self.rag_engine.as_tool_response(
                query=args["query"],
                top_k=args.get("top_k", 5),
                hops=args.get("hops", 1),
                filters=args.get("filters"),
            )

        if tool_name == "web_search":
            return await self.web_engine.as_tool_response(
                query=args["query"],
                engines=args.get("engines"),
                recency_days=args.get("recency_days"),
                max_results=args.get("max_results", 5),
            )

        if tool_name == "reconcile_facts":
            res = self.reconciler.reconcile(
                claim=args["claim"],
                rag_evidence=args["rag_evidence"],
                web_evidence=args["web_evidence"],
            )
            return res.to_tool_payload()

        if tool_name == "calculate":
            calc_res = calculate(
                expression=args["expression"],
                variables=args.get("variables"),
                precision=args.get("precision", 6),
            )
            return calc_res.to_tool_payload()

        return {
            "status": "error",
            "error_code": "unknown_tool",
            "tool": tool_name,
        }

    def execute_sync(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Synchronous convenience wrapper for CLI / non-async callers."""
        return asyncio.run(self.execute(name, arguments))

    async def execute_as_json(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute tool call and return UTF-8 JSON ready for Qwen `<tool_response>` wrapping."""
        payload = await self.execute(name, arguments)
        return json.dumps(payload, ensure_ascii=False)
