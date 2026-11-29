"""AAIP Tools Package: Schemas, Qwen2.5 Parser, Safe Calculator, Jalali Calendar & Unified Dispatcher."""

from aaip.tools.calculator import CalculationResult, CalculationSecurityError, calculate
from aaip.tools.dispatcher import AAIPToolDispatcher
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
