"""Strict and lenient parser/formatter for Qwen2.5 `<tool_call>` + `<think>` outputs.

Design guarantees (counterexample-hardened):
1. Code-safe masking: literal `<tool_call>` / `<tool_response>` inside Markdown code
   fences or inline code NEVER triggers false tool execution or false hallucination flags.
2. Detects assistant hallucination of `<tool_response>` (critical SFT & eval guard).
3. Parses optional `<think>...</think>` reasoning preceding one or multiple parallel
   `<tool_call>...</tool_call>` blocks.
4. Supports `strict=True` (exact JSON + exact tool name, for dataset & benchmark grading)
   and `strict=False` (lenient runtime parsing tolerating trailing commas, stringified
   JSON arguments, and CamelCase tool-name slips from 0.5B models).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from aaip.data.thinking_formatter import (
    _THINK_TAG_RE,
    _strip_code_preserving_length,
)
from aaip.tools.schemas import ToolValidationResult, validate_tool_call

_TOOL_CALL_OPEN_CLOSE_RE = re.compile(r"<tool_call>[\s\S]*?</tool_call>")
_TOOL_CALL_TAG_RE = re.compile(r"</?tool_call>")
_TOOL_RESPONSE_TAG_RE = re.compile(r"</?tool_response>")
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


@dataclass
class ParsedToolCall:
    """One `<tool_call>...</tool_call>` block extracted from an assistant turn."""

    raw_body: str
    name: str | None
    arguments: Any
    parse_error: str | None = None
    validation: ToolValidationResult | None = None

    @property
    def is_valid(self) -> bool:
        return (
            self.parse_error is None
            and self.validation is not None
            and self.validation.is_valid
        )


@dataclass
class ParsedAssistantTurn:
    """Structured parse result for an assistant output in tool-enabled AAIP mode."""

    thinking: str | None
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    final_answer: str = ""
    has_unclosed_tool_call: bool = False
    has_hallucinated_tool_response: bool = False
    errors: list[str] = field(default_factory=list)

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0

    @property
    def all_tool_calls_valid(self) -> bool:
        return (
            not self.has_unclosed_tool_call
            and not self.has_hallucinated_tool_response
            and len(self.tool_calls) > 0
            and all(tc.is_valid for tc in self.tool_calls)
        )


def has_hallucinated_tool_response(text: str) -> bool:
    """Return True if an assistant turn contains `<tool_response>` outside code blocks."""
    if not text:
        return False
    masked = _strip_code_preserving_length(text)
    return bool(_TOOL_RESPONSE_TAG_RE.search(masked))


def format_tool_call_xml(name: str, arguments: dict[str, Any]) -> str:
    """Format a tool call in exact Qwen2.5-0.5B-Instruct chat_template syntax."""
    payload = {"name": name, "arguments": arguments}
    return f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>"


def format_tool_response_xml(payload: str | dict[str, Any] | list[Any]) -> str:
    """Format a tool result payload in exact Qwen2.5 `<tool_response>` XML wrapper."""
    body = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"<tool_response>\n{body}\n</tool_response>"


def _decode_tool_json(raw_body: str, *, strict: bool) -> tuple[dict[str, Any] | None, str | None]:
    body = raw_body.strip()
    if not body:
        return None, "empty_tool_call_body"
    try:
        obj = json.loads(body)
    except json.JSONDecodeError as exc:
        if strict:
            return None, f"invalid_json:{exc.msg}"
        # Lenient runtime fallback: repair common trailing commas emitted by 0.5B models
        repaired = _TRAILING_COMMA_RE.sub(r"\1", body)
        try:
            obj = json.loads(repaired)
        except json.JSONDecodeError as exc2:
            return None, f"invalid_json:{exc2.msg}"

    if not isinstance(obj, dict):
        return None, f"tool_call_not_json_object:{type(obj).__name__}"
    return obj, None


def parse_assistant_turn(
    text: str,
    *,
    strict: bool = True,
    allowed_tools: set[str] | None = None,
) -> ParsedAssistantTurn:
    """Parse `<think>`, `<tool_call>` blocks, hallucinated `<tool_response>`, and text.

    Counterexample guards:
    - Ignores `<tool_call>` / `<think>` / `<tool_response>` inside fenced or inline code.
    - Detects unclosed `<tool_call>` (e.g., generation cutoff or malformed tag).
    - Validates every extracted tool call against AAIP JSON schemas.
    """
    raw = (text or "").strip()
    if not raw:
        return ParsedAssistantTurn(thinking=None, final_answer="")

    masked = _strip_code_preserving_length(raw)
    errors: list[str] = []

    hallucinated_resp = bool(_TOOL_RESPONSE_TAG_RE.search(masked))
    if hallucinated_resp:
        errors.append("hallucinated_tool_response")

    # 1. Extract optional leading `<think>...</think>` outside code blocks
    thinking: str | None = None
    body_start = 0
    think_matches = list(_THINK_TAG_RE.finditer(masked))
    if think_matches:
        first_t = think_matches[0]
        if first_t.group(0) == "<think>":
            close_t = next((m for m in think_matches[1:] if m.group(0) == "</think>"), None)
            if close_t is not None:
                thinking = raw[first_t.end() : close_t.start()].strip() or None
                body_start = close_t.end()
            else:
                errors.append("unclosed_think_tag")
                thinking = raw[first_t.end() :].strip() or None
                body_start = len(raw)

    # 2. Extract `<tool_call>...</tool_call>` blocks from remainder outside code blocks
    remainder_raw = raw[body_start:]
    remainder_masked = masked[body_start:]

    all_tc_tags = list(_TOOL_CALL_TAG_RE.finditer(remainder_masked))
    open_count = sum(1 for m in all_tc_tags if m.group(0) == "<tool_call>")
    close_count = sum(1 for m in all_tc_tags if m.group(0) == "</tool_call>")
    unclosed_tc = open_count != close_count

    # Also verify strict alternating open/close order
    if not unclosed_tc:
        expected = "<tool_call>"
        for m in all_tc_tags:
            if m.group(0) != expected:
                unclosed_tc = True
                break
            expected = "</tool_call>" if expected == "<tool_call>" else "<tool_call>"

    if unclosed_tc:
        errors.append("malformed_or_unclosed_tool_call_tag")

    parsed_calls: list[ParsedToolCall] = []
    spans_to_remove: list[tuple[int, int]] = []
    for match in _TOOL_CALL_OPEN_CLOSE_RE.finditer(remainder_masked):
        spans_to_remove.append((match.start(), match.end()))
        inner_start = match.start() + len("<tool_call>")
        inner_end = match.end() - len("</tool_call>")
        inner_raw = remainder_raw[inner_start:inner_end].strip()

        payload, json_err = _decode_tool_json(inner_raw, strict=strict)
        if json_err is not None or payload is None:
            parsed_calls.append(
                ParsedToolCall(
                    raw_body=inner_raw,
                    name=None,
                    arguments=None,
                    parse_error=json_err,
                )
            )
            errors.append(json_err or "tool_call_decode_failed")
            continue

        # Check top-level keys of payload
        extra_top_keys = set(payload.keys()) - {"name", "arguments"}
        if strict and extra_top_keys:
            err_msg = f"unexpected_tool_call_top_keys:{sorted(extra_top_keys)}"
            parsed_calls.append(
                ParsedToolCall(
                    raw_body=inner_raw,
                    name=payload.get("name"),
                    arguments=payload.get("arguments"),
                    parse_error=err_msg,
                )
            )
            errors.append(err_msg)
            continue

        tc_name = payload.get("name")
        tc_args = payload.get("arguments")

        # In lenient runtime mode, parse stringified JSON arguments if emitted by 0.5B model
        if not strict and isinstance(tc_args, str):
            try:
                tc_args = json.loads(tc_args)
            except json.JSONDecodeError:
                pass

        if not isinstance(tc_name, str) or not tc_name.strip():
            parsed_calls.append(
                ParsedToolCall(
                    raw_body=inner_raw,
                    name=None,
                    arguments=tc_args,
                    parse_error="missing_tool_name",
                )
            )
            errors.append("missing_tool_name")
            continue

        validation = validate_tool_call(
            tc_name,
            tc_args,
            strict=strict,
            allowed_tools=allowed_tools,
        )
        if not validation.is_valid:
            errors.extend(validation.errors)

        parsed_calls.append(
            ParsedToolCall(
                raw_body=inner_raw,
                name=validation.canonical_name or tc_name,
                arguments=validation.normalized_arguments if validation.is_valid else tc_args,
                parse_error=None,
                validation=validation,
            )
        )

    # 3. Assemble remaining visible text outside `<think>` and `<tool_call>` blocks
    if spans_to_remove:
        pieces: list[str] = []
        cursor = 0
        for s, e in spans_to_remove:
            pieces.append(remainder_raw[cursor:s])
            cursor = e
        pieces.append(remainder_raw[cursor:])
        final_answer = "".join(pieces).strip()
    else:
        final_answer = remainder_raw.strip()

    return ParsedAssistantTurn(
        thinking=thinking,
        tool_calls=parsed_calls,
        final_answer=final_answer,
        has_unclosed_tool_call=unclosed_tc,
        has_hallucinated_tool_response=hallucinated_resp,
        errors=errors,
    )
