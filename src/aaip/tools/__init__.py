"""AAIP Tools Package: Schemas, Qwen2.5 Parser, Safe Calculator, Jalali Calendar & Unified Dispatcher."""

from typing import Any

from aaip.tools.calculator import CalculationResult, CalculationSecurityError, calculate


def __getattr__(name: str) -> Any:
    """Import `AAIPToolDispatcher` lazily.

    `aaip.tools.dispatcher` pulls the whole web/meta-search stack (httpx, bs4 helpers). The
    dataset builder and the evaluator only need the frozen contracts, so importing them must not
    require the HTTP stack: that mismatch is exactly what broke the CI run with
    `ModuleNotFoundError: No module named 'httpx'`.
    """
    if name == "AAIPToolDispatcher":
        from aaip.tools.dispatcher import AAIPToolDispatcher as _Dispatcher

        return _Dispatcher
    raise AttributeError(f"module 'aaip.tools' has no attribute {name!r}")
from aaip.tools.jalali import (
    extract_canonical_dates,
    gregorian_to_jalali,
    is_jalali_leap_year,
    jalali_to_gregorian,
)
from aaip.tools.parser import (
    ParsedAssistantTurn,
    ParsedToolCall,
    format_tool_call_xml,
    format_tool_response_xml,
    has_hallucinated_tool_response,
    parse_assistant_turn,
)
from aaip.tools.schemas import (
    AAIP_TOOL_NAMES,
    AAIP_TOOLS_OPENAI_SPEC,
    ALLOWED_WEB_ENGINES,
    ToolValidationResult,
    canonicalize_tool_name,
    get_aaip_tools,
    validate_tool_call,
)

__all__ = [
    "AAIPToolDispatcher",
    "AAIP_TOOL_NAMES",
    "AAIP_TOOLS_OPENAI_SPEC",
    "ALLOWED_WEB_ENGINES",
    "CalculationResult",
    "CalculationSecurityError",
    "ParsedAssistantTurn",
    "ParsedToolCall",
    "ToolValidationResult",
    "calculate",
    "canonicalize_tool_name",
    "extract_canonical_dates",
    "format_tool_call_xml",
    "format_tool_response_xml",
    "get_aaip_tools",
    "gregorian_to_jalali",
    "has_hallucinated_tool_response",
    "is_jalali_leap_year",
    "jalali_to_gregorian",
    "parse_assistant_turn",
    "validate_tool_call",
]
