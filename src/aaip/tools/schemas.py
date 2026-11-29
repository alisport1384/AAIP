"""Official JSON schemas and strict/lenient validators for the 4 core AAIP tools.

Aligned 100% with `Qwen/Qwen2.5-0.5B-Instruct` native `<tools>` / `<tool_call>` format
and the AAIP Master Roadmap (Phase 2 -> Phase 5):
1. `rag_search`      — Deep Hybrid Persian RAG search over local knowledge base.
2. `web_search`      — Multi-engine web search (Meta-Search).
3. `reconcile_facts` — Cross-check & conflict resolution across RAG & web evidence.
4. `calculate`       — Exact symbolic/numeric calculation via Python/SymPy sandbox.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Final

ALLOWED_WEB_ENGINES: Final[tuple[str, ...]] = (
    "google",
    "bing",
    "duckduckgo",
    "brave",
    "wikipedia",
    "searxng",
)

AAIP_TOOLS_OPENAI_SPEC: Final[list[dict[str, Any]]] = [
    {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": (
                "Search the user's local/private Persian and bilingual knowledge base using "
                "deep hybrid retrieval (dense BGE-M3 + sparse BM25 + reranker). Use for "
                "questions about local documents, internal notes, files, or stored knowledge."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Focused search query in Persian or English.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of top reranked chunks to return (1 to 20).",
                        "default": 5,
                        "minimum": 1,
                        "maximum": 20,
                    },
                    "hops": {
                        "type": "integer",
                        "description": "Multi-hop deep retrieval depth (1 for standard, 2-3 for multi-hop synthesis).",
                        "default": 1,
                        "minimum": 1,
                        "maximum": 3,
                    },
                    "filters": {
                        "type": "object",
                        "description": "Optional metadata filters (e.g. {'doc_type': 'pdf', 'language': 'fa'}).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live internet across multiple search engines for up-to-date facts, "
                "prices, news, software releases, or external verification."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Web search query in Persian or English.",
                    },
                    "engines": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(ALLOWED_WEB_ENGINES)},
                        "description": "Optional subset of search engines to query.",
                    },
                    "recency_days": {
                        "type": "integer",
                        "description": "Optional freshness window in days (e.g. 1, 7, 30, 365).",
                        "minimum": 1,
                        "maximum": 3650,
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum deduplicated web results to return (1 to 15).",
                        "default": 5,
                        "minimum": 1,
                        "maximum": 15,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reconcile_facts",
            "description": (
                "Cross-check and reconcile claims across local RAG evidence and live web evidence "
                "to detect agreements, outdated documents, or direct contradictions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "claim": {
                        "type": "string",
                        "description": "The specific claim or question to cross-check across sources.",
                    },
                    "rag_evidence": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Relevant facts/snippets retrieved from local RAG sources.",
                    },
                    "web_evidence": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Relevant facts/snippets retrieved from live web sources.",
                    },
                },
                "required": ["claim", "rag_evidence", "web_evidence"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Execute exact mathematical, financial, statistical, algebraic, or unit-conversion "
                "calculations inside a deterministic Python/SymPy sandbox. Always use this tool "
                "instead of mental arithmetic for multi-digit numbers, percentages, or equations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical or SymPy expression (e.g. '(1250000 * 1.09) - 150000' or 'solve(x**2 - 5*x + 6, x)').",
                    },
                    "variables": {
                        "type": "object",
                        "description": "Optional numeric variable bindings (e.g. {'price': 450000, 'tax': 0.09}).",
                    },
                    "precision": {
                        "type": "integer",
                        "description": "Decimal precision digits for floating results (0 to 15).",
                        "default": 6,
                        "minimum": 0,
                        "maximum": 15,
                    },
                },
                "required": ["expression"],
            },
        },
    },
]

AAIP_TOOL_NAMES: Final[tuple[str, ...]] = tuple(
    t["function"]["name"] for t in AAIP_TOOLS_OPENAI_SPEC
)

_SPEC_BY_NAME: Final[dict[str, dict[str, Any]]] = {
    t["function"]["name"]: t["function"] for t in AAIP_TOOLS_OPENAI_SPEC
}

_CANONICAL_LOOKUP: Final[dict[str, str]] = {
    name.lower().replace("-", "_").replace(" ", "_"): name for name in AAIP_TOOL_NAMES
}
# Common CamelCase aliases small 0.5B models occasionally emit at runtime
_CANONICAL_LOOKUP.update(
    {
        "ragsearch": "rag_search",
        "websearch": "web_search",
        "reconcilefacts": "reconcile_facts",
        "calculator": "calculate",
        "calc": "calculate",
    }
)


def get_aaip_tools(names: list[str] | None = None) -> list[dict[str, Any]]:
    """Return deep-copied OpenAI/Qwen2.5 tool specifications (all 4 or a chosen subset)."""
    if names is None:
        return copy.deepcopy(AAIP_TOOLS_OPENAI_SPEC)
    wanted = set(names)
    unknown = wanted - set(AAIP_TOOL_NAMES)
    if unknown:
        raise ValueError(f"Unknown AAIP tool names: {sorted(unknown)}")
    return [
        copy.deepcopy(t) for t in AAIP_TOOLS_OPENAI_SPEC if t["function"]["name"] in wanted
    ]


def canonicalize_tool_name(name: str, *, strict: bool = True) -> str | None:
    """Resolve a tool name to its canonical AAIP name.

    - `strict=True` (used for training data & benchmark scoring): requires exact match.
    - `strict=False` (used in lenient runtime execution): normalizes casing/CamelCase
      slips such as `RagSearch` -> `rag_search` (lesson from Nivara #382 for 0.5B models).
    """
    if not isinstance(name, str) or not name.strip():
        return None
    raw = name.strip()
    if raw in _SPEC_BY_NAME:
        return raw
    if strict:
        return None
    key = raw.lower().replace("-", "_").replace(" ", "_")
    if key in _CANONICAL_LOOKUP:
        return _CANONICAL_LOOKUP[key]
    compact = key.replace("_", "")
    return _CANONICAL_LOOKUP.get(compact)


@dataclass
class ToolValidationResult:
    """Outcome of validating a parsed tool call against AAIP schemas."""

    is_valid: bool
    canonical_name: str | None
    normalized_arguments: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _is_strict_int(value: Any) -> bool:
    """Python counterexample guard: `isinstance(True, int)` is True, so explicitly exclude bool!"""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_tool_call(
    name: str,
    arguments: Any,
    *,
    strict: bool = True,
    allowed_tools: set[str] | None = None,
) -> ToolValidationResult:
    """Validate tool name and arguments against official AAIP JSON schemas."""
    errors: list[str] = []
    canonical = canonicalize_tool_name(name, strict=strict)
    if canonical is None:
        return ToolValidationResult(
            is_valid=False,
            canonical_name=None,
            errors=[f"unknown_tool:{name!r}"],
        )

    if allowed_tools is not None and canonical not in allowed_tools:
        return ToolValidationResult(
            is_valid=False,
            canonical_name=canonical,
            errors=[f"disallowed_tool:{canonical}"],
        )

    if not isinstance(arguments, dict):
        return ToolValidationResult(
            is_valid=False,
            canonical_name=canonical,
            errors=[f"arguments_not_object:{type(arguments).__name__}"],
        )

    params_schema = _SPEC_BY_NAME[canonical]["parameters"]
    props: dict[str, dict[str, Any]] = params_schema["properties"]
    required: list[str] = params_schema.get("required", [])

    # 1. Check required keys
    for req in required:
        if req not in arguments:
            errors.append(f"missing_required:{req}")

    # 2. Reject unknown/hallucinated argument keys
    for key in arguments:
        if key not in props:
            errors.append(f"unexpected_argument:{key}")

    normalized: dict[str, Any] = {}

    # 3. Validate each provided argument's type, non-emptiness, and bounds
    for key, val in arguments.items():
        if key not in props:
            continue
        pspec = props[key]
        expected_type = pspec["type"]

        if val is None and key not in required:
            continue

        if expected_type == "string":
            if not isinstance(val, str) or not val.strip():
                errors.append(f"invalid_string:{key}")
            else:
                normalized[key] = val.strip()

        elif expected_type == "integer":
            if not _is_strict_int(val):
                errors.append(f"invalid_integer:{key}")
            else:
                if "minimum" in pspec and val < pspec["minimum"]:
                    errors.append(f"below_minimum:{key}:{val}<{pspec['minimum']}")
                elif "maximum" in pspec and val > pspec["maximum"]:
                    errors.append(f"above_maximum:{key}:{val}>{pspec['maximum']}")
                else:
                    normalized[key] = val

        elif expected_type == "array":
            if not isinstance(val, list):
                errors.append(f"invalid_array:{key}")
            else:
                item_spec = pspec.get("items", {})
                item_type = item_spec.get("type")
                enum_vals = set(item_spec.get("enum", []))
                clean_items: list[Any] = []
                for idx, elem in enumerate(val):
                    if item_type == "string":
                        if not isinstance(elem, str) or not elem.strip():
                            errors.append(f"invalid_array_item:{key}[{idx}]")
                            continue
                        cleaned_elem = elem.strip()
                        if enum_vals:
                            candidate = cleaned_elem.lower() if not strict else cleaned_elem
                            if candidate not in enum_vals:
                                errors.append(f"invalid_enum:{key}[{idx}]:{cleaned_elem}")
                                continue
                            cleaned_elem = candidate
                        clean_items.append(cleaned_elem)
                    else:
                        clean_items.append(elem)
                # For reconcile_facts, allow an empty list on one side only if not both empty
                normalized[key] = clean_items

        elif expected_type == "object":
            if not isinstance(val, dict):
                errors.append(f"invalid_object:{key}")
            else:
                if canonical == "calculate" and key == "variables":
                    bad_vars = [
                        vk for vk, vv in val.items() if not isinstance(vk, str) or not _is_strict_number(vv)
                    ]
                    if bad_vars:
                        errors.append(f"invalid_variable_values:{bad_vars}")
                        continue
                normalized[key] = dict(val)

    # Tool-specific cross-field semantic checks
    if canonical == "reconcile_facts" and "rag_evidence" in normalized and "web_evidence" in normalized:
        if not normalized["rag_evidence"] and not normalized["web_evidence"]:
            errors.append("reconcile_requires_at_least_one_evidence_item")

    if canonical == "web_search" and "engines" in normalized and len(normalized["engines"]) == 0:
        errors.append("empty_engines_list")

    return ToolValidationResult(
        is_valid=len(errors) == 0,
        canonical_name=canonical,
        normalized_arguments=normalized,
        errors=errors,
    )
