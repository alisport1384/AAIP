"""Phase 4: Continuous Multi-Step Agent Turn Loop (`Stop / Play` SSE State Machine) + 4 Qwen3 Anti-Bug Guards.

Implements the Master Guide's Phase 4 backend loop:
1. Continuous turn control (`MAX_STEPS = 15`): stays alive across multi-step tool calls
   (`finish_reason == "tool_calls"`) until the model emits a terminal answer without tool
   calls (`finish_reason == "stop"`) OR invokes `ask_user(question, options)`.
2. Parallel tool execution (`asyncio.gather`) when multiple tool calls appear in one turn.
3. Physical write isolation: `dispatch_read_only_tool` strictly enforces `allow_commit=False`
   from Phase 0 `contracts.py` — `kb_commit_discovery` is IMPOSSIBLE to invoke here (0.0% leak).
4. All 4 critical Qwen family anti-bug guards:
   - Guard 1 (Empty Post-`</think>` Retry): if `not tool_calls` AND visible prose outside
     `<think>...</think>` is empty, do NOT close the SSE stream; retry up to 2 times.
   - Guard 2 (`Stop` / `asyncio.CancelledError` ChatML Recovery): if the user aborts mid-tool,
     inject synthetic `<tool_response>{"status": "stopped_by_user"}</tool_response>` for every
     pending tool call so ChatML pairing never breaks on the next user turn.
   - Guard 3 (Strict JSON Truncation Recovery): malformed/truncated tool-call JSON never crashes
     or executes; returns a structured recovery error inside `<tool_response>` so the model retries.
   - Guard 4 (Mid-Turn History Compression > 8 Steps): after step 8, compresses bulky earlier
     `<tool_response>` blocks (steps 1..4) into concise summaries (`<= 350 chars`) to keep context lean.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Final

from aaip.tools.contracts import validate_tool_call_arguments
from aaip.tools.sandbox_bash import run_safe_bash
from aaip.vault.dialectical_vault import DialecticalVault
from aaip.web.reader_gateway import read_webpage_safe
from aaip.web.search_gateway import MultiEngineSearchGateway

DEFAULT_MAX_STEPS: Final[int] = 15
DEFAULT_EMPTY_RETRIES: Final[int] = 2
HISTORY_COMPRESS_TRIGGER_STEP: Final[int] = 8
COMPRESSED_TOOL_RESPONSE_MAX_CHARS: Final[int] = 350

_THINK_BLOCK_RE: Final[re.Pattern[str]] = re.compile(r"<think>.*?</think>", re.DOTALL)
_TOOL_RESPONSE_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"<tool_response>(.*?)</tool_response>", re.DOTALL
)


@dataclass
class AgentToolCall:
    """Normalized tool call emitted by Qwen (`vLLM`, `llama.cpp`, or HF backend)."""

    call_id: str
    name: str
    raw_arguments: str | dict[str, Any]


@dataclass
class AgentStepOutput:
    """Single generation step returned by the underlying LLM backend."""

    content: str = ""
    tool_calls: list[AgentToolCall] = field(default_factory=list)
    finish_reason: str = "stop"  # "stop" | "tool_calls" | "length"

    def to_assistant_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            serialized: list[dict[str, Any]] = []
            for tc in self.tool_calls:
                args_val = (
                    tc.raw_arguments
                    if isinstance(tc.raw_arguments, str)
                    else json.dumps(tc.raw_arguments, ensure_ascii=False)
                )
                serialized.append(
                    {
                        "id": tc.call_id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": args_val},
                    }
                )
            msg["tool_calls"] = serialized
        return msg


@dataclass
class AgentTurnResult:
    """Structured final outcome of a continuous multi-step agent turn."""

    messages: list[dict[str, Any]]
    final_answer: str
    steps_executed: int
    empty_retries_used: int
    compressed_history_count: int
    stopped_by_ask_user: bool
    ask_user_payload: dict[str, Any] | None
    tool_trace: list[dict[str, Any]]
    events: list[dict[str, Any]]


def strip_think_blocks(text: str) -> str:
    """Return visible assistant prose outside `<think>...</think>` blocks."""
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def pack_qwen_tool_responses(tool_results: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """Pack one or more tool outputs into the exact Qwen `<tool_response>` user message format."""
    blocks: list[str] = []
    for call_id, payload in tool_results:
        wrapped = {"call_id": call_id, **payload}
        body = json.dumps(wrapped, ensure_ascii=False)
        blocks.append(f"<tool_response>\n{body}\n</tool_response>")
    return {"role": "user", "content": "\n".join(blocks), "_aaip_tool_turn": True}


def compress_early_tool_history(
    messages: list[dict[str, Any]],
    *,
    keep_recent_tool_turns: int = 4,
    max_block_chars: int = COMPRESSED_TOOL_RESPONSE_MAX_CHARS,
) -> int:
    """Guard 4: Compress bulky `<tool_response>` blocks from earlier steps (1..4) once step >= 8."""
    tool_msg_indices = [
        i
        for i, m in enumerate(messages)
        if m.get("role") == "user" and "<tool_response>" in str(m.get("content", ""))
    ]
    if len(tool_msg_indices) <= keep_recent_tool_turns:
        return 0

    to_compress = tool_msg_indices[:-keep_recent_tool_turns]
    compressed_count = 0
    for idx in to_compress:
        content = str(messages[idx].get("content", ""))
        if len(content) <= max_block_chars + 60:
            continue

        def _shrink(match: re.Match[str]) -> str:
            inner = match.group(1).strip()
            if len(inner) <= max_block_chars:
                return match.group(0)
            summary = inner[:max_block_chars].rstrip()
            compact = json.dumps(
                {"compressed_summary": summary, "original_chars": len(inner)},
                ensure_ascii=False,
            )
            return f"<tool_response>\n{compact}\n</tool_response>"

        new_content = _TOOL_RESPONSE_TAG_RE.sub(_shrink, content)
        if new_content != content:
            messages[idx] = {**messages[idx], "content": new_content}
            compressed_count += 1
    return compressed_count


class ReadOnlyToolDispatcher:
    """Physical read-only dispatcher binding ONLY the 6 frozen public tools (0% write access)."""

    def __init__(
        self,
        *,
        vault: DialecticalVault | None = None,
        search_gateway: MultiEngineSearchGateway | None = None,
        bash_timeout_sec: float = 15.0,
        resolve_dns: bool = True,
    ) -> None:
        self.vault = vault
        self.search_gateway = search_gateway or MultiEngineSearchGateway()
        self.bash_timeout_sec = float(bash_timeout_sec)
        self.resolve_dns = bool(resolve_dns)

    async def dispatch(self, tool_name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        """Validate against frozen contracts (`allow_commit=False`) and execute off the event loop."""
        ok, err, norm = validate_tool_call_arguments(tool_name, raw_args, allow_commit=False)
        if not ok:
            return {"ok": False, "error": err}

        if tool_name == "kb_list_categories":
            if self.vault is None:
                return {"ok": True, "categories": [], "total_cards": 0}
            return self.vault.kb_list_categories()

        if tool_name == "kb_query":
            if self.vault is None:
                return {"ok": True, "count": 0, "cards": []}
            return await asyncio.to_thread(
                self.vault.kb_query,
                norm["category_slug"],
                norm["query"],
                top_k=norm["top_k"],
            )

        if tool_name == "web_search":
            return await asyncio.to_thread(
                self.search_gateway.search,
                norm["query"],
                norm["engine_group"],
                time_range=norm["time_range"],
                domain_filter=norm["domain_filter"],
                exact_phrase=norm["exact_phrase"],
            )

        if tool_name == "read_webpage":
            return await asyncio.to_thread(
                read_webpage_safe,
                norm["url"],
                norm["focus_query"],
                resolve_dns=self.resolve_dns,
            )

        if tool_name == "bash":
            return await asyncio.to_thread(
                run_safe_bash,
                norm["command"],
                timeout_sec=self.bash_timeout_sec,
            )

        if tool_name == "ask_user":
            return {
                "ok": True,
                "status": "awaiting_user_response",
                "question": norm["question"],
                "options": norm["options"],
            }

        return {"ok": False, "error": f"Disallowed or unhandled tool: {tool_name!r}"}


async def run_epistemic_agent_turn(
    messages: list[dict[str, Any]],
    generate_fn: Callable[[list[dict[str, Any]]], Awaitable[AgentStepOutput]],
    tool_executor: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]],
    *,
    sse_emit: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_empty_retries: int = DEFAULT_EMPTY_RETRIES,
) -> AgentTurnResult:
    """Execute a continuous multi-step Qwen agent turn with all 4 anti-bug guards active.

    Caller can cancel this coroutine (e.g. when frontend presses Stop via `AbortController`)
    at any point; Guard 2 guarantees `messages` remains valid ChatML with paired `<tool_response>`.
    """
    events: list[dict[str, Any]] = []
    tool_trace: list[dict[str, Any]] = []
    empty_retries = 0
    compressed_total = 0
    pending_tool_calls: list[AgentToolCall] = []

    async def _emit(event_name: str, data: dict[str, Any]) -> None:
        events.append({"event": event_name, "data": data})
        if sse_emit is not None:
            await sse_emit(event_name, data)

    try:
        steps_executed = 0
        for step in range(1, max_steps + 1):
            steps_executed = step

            # Guard 4: Compress older bulky `<tool_response>` history once step >= 8
            if step >= HISTORY_COMPRESS_TRIGGER_STEP:
                compressed_total += compress_early_tool_history(messages)

            resp = await generate_fn(messages)
            visible_text = strip_think_blocks(resp.content)

            # Guard 1: Prevent silent empty termination right after `</think>`
            if not resp.tool_calls and not visible_text and empty_retries < max_empty_retries:
                empty_retries += 1
                await _emit("retry_empty", {"step": step, "attempt": empty_retries})
                continue

            messages.append(resp.to_assistant_message())

            # Terminal turn without tool calls -> emit answer & [DONE] (Play button returns!)
            if not resp.tool_calls:
                await _emit("answer", {"delta": visible_text, "step": step})
                await _emit("done", {"status": "completed", "steps": step})
                return AgentTurnResult(
                    messages=messages,
                    final_answer=visible_text,
                    steps_executed=step,
                    empty_retries_used=empty_retries,
                    compressed_history_count=compressed_total,
                    stopped_by_ask_user=False,
                    ask_user_payload=None,
                    tool_trace=tool_trace,
                    events=events,
                )

            pending_tool_calls = list(resp.tool_calls)
            parsed_calls: list[tuple[AgentToolCall, dict[str, Any]]] = []
            tool_results: list[tuple[str, dict[str, Any]]] = []

            # Guard 3: Strict JSON parsing & frozen read-only schema check BEFORE execution
            for tc in pending_tool_calls:
                if isinstance(tc.raw_arguments, dict):
                    parsed_obj = tc.raw_arguments
                else:
                    try:
                        parsed_obj = json.loads(tc.raw_arguments)
                    except (json.JSONDecodeError, TypeError):
                        err_payload = {
                            "ok": False,
                            "error": "Arguments truncated or invalid JSON; split or shorten call.",
                        }
                        tool_results.append((tc.call_id, err_payload))
                        tool_trace.append({"step": step, "name": tc.name, "status": "json_truncated"})
                        await _emit("tool_call", {"name": tc.name, "status": "error", "error": err_payload["error"]})
                        continue

                ok_schema, err_msg, norm_args = validate_tool_call_arguments(
                    tc.name, parsed_obj, allow_commit=False
                )
                if not ok_schema:
                    err_payload = {"ok": False, "error": err_msg}
                    tool_results.append((tc.call_id, err_payload))
                    tool_trace.append({"step": step, "name": tc.name, "status": "blocked_or_invalid"})
                    await _emit("tool_call", {"name": tc.name, "status": "blocked", "error": err_msg})
                    continue

                parsed_calls.append((tc, norm_args))
                await _emit("tool_call", {"name": tc.name, "status": "running", "args": norm_args})

            # Execute all valid tool calls for this step concurrently via asyncio.gather
            if parsed_calls:
                outputs = await asyncio.gather(
                    *(tool_executor(tc.name, args) for tc, args in parsed_calls)
                )
                for (tc, args), out in zip(parsed_calls, outputs):
                    tool_results.append((tc.call_id, out))
                    tool_trace.append(
                        {"step": step, "name": tc.name, "args": args, "status": "done", "ok": out.get("ok", True)}
                    )
                    await _emit("tool_call", {"name": tc.name, "status": "done"})

            messages.append(pack_qwen_tool_responses(tool_results))
            pending_tool_calls = []

            # Voluntary turn handoff if `ask_user` was invoked
            ask_call = next(((tc, args) for tc, args in parsed_calls if tc.name == "ask_user"), None)
            if ask_call is not None:
                _, ask_args = ask_call
                await _emit("ask_user", ask_args)
                await _emit("done", {"status": "awaiting_user", "steps": step})
                return AgentTurnResult(
                    messages=messages,
                    final_answer=ask_args["question"],
                    steps_executed=step,
                    empty_retries_used=empty_retries,
                    compressed_history_count=compressed_total,
                    stopped_by_ask_user=True,
                    ask_user_payload=ask_args,
                    tool_trace=tool_trace,
                    events=events,
                )

        # Max step cap reached cleanly
        fallback = "سقف گام‌های مجاز ابزار به پایان رسید؛ بر اساس اطلاعات جمع‌آوری‌شده می‌توانید سوال را دقیق‌تر ادامه دهید."
        await _emit("answer", {"delta": fallback, "step": steps_executed})
        await _emit("done", {"status": "max_steps_reached", "steps": steps_executed})
        return AgentTurnResult(
            messages=messages,
            final_answer=fallback,
            steps_executed=steps_executed,
            empty_retries_used=empty_retries,
            compressed_history_count=compressed_total,
            stopped_by_ask_user=False,
            ask_user_payload=None,
            tool_trace=tool_trace,
            events=events,
        )
    except asyncio.CancelledError:
        # Guard 2: User clicked Stop mid-tool -> patch open tool calls with synthetic response
        if pending_tool_calls:
            aborted = [(tc.call_id, {"status": "stopped_by_user"}) for tc in pending_tool_calls]
            messages.append(pack_qwen_tool_responses(aborted))
        raise


__all__ = [
    "AgentStepOutput",
    "AgentToolCall",
    "AgentTurnResult",
    "COMPRESSED_TOOL_RESPONSE_MAX_CHARS",
    "DEFAULT_EMPTY_RETRIES",
    "DEFAULT_MAX_STEPS",
    "HISTORY_COMPRESS_TRIGGER_STEP",
    "ReadOnlyToolDispatcher",
    "compress_early_tool_history",
    "pack_qwen_tool_responses",
    "run_epistemic_agent_turn",
    "strip_think_blocks",
]
