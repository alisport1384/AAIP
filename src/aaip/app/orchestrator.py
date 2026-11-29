"""Unified Streaming Multi-Turn Agentic Orchestrator for AAIP Phase 6.

Connects ALL 5 AAIP phases behind one SSE-ready async event stream:
- Phase 1: `ChatSession`, `SessionStore`, `ContextWindowManager` (strict Qwen multi-turn
  rule: historical `<think>` NEVER reinjected into prompt; rolling summary >70% budget),
  Persian normalization, inline `/think` & `/no_think` (`/فکر` & `/مستقیم`) directives.
- Phase 2: `AAIP_TOOL_SCHEMAS`, `parse_assistant_turn`, `format_tool_response_xml`.
- Phase 3: `DeepHybridRAGEngine` (`rag_search`, 1..3 hops).
- Phase 4: `MultiEngineMetaSearch` (`web_search`, async parallel with timeout isolation).
- Phase 5: `InformationReconciler` (`reconcile_facts`), `SafeCalculator` (`calculate`),
  and `AAIPToolDispatcher`.

Supports 3 pluggable runtime modes (100% online, no local PC required):
1. `orchestrated` (default zero-GPU cloud mode): autonomously plans and runs real Phase 3–5
   tools according to user toggles and prompt intent, streaming transparent Persian deep
   thinking, tool telemetry, source cards, reconciliation verdicts, and grounded answers.
2. `openai_compatible`: connects via `httpx.AsyncClient` to any OpenAI-compatible API
   (vLLM, HF Inference Endpoints, OpenRouter, Together, Groq) with full multi-round tool loop.
3. `huggingface`: runs a fine-tuned `AAIP-Qwen2.5-0.5B` (bf16/fp16 or LoRA) model in a
   worker thread (`asyncio.to_thread`) with full Qwen `<tool_call>` parsing & execution loop.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Final

import httpx

from aaip.app.cache import BoundedTTLCache
from aaip.data.persian_cleaner import normalize_persian_text
from aaip.inference.chat_engine import (
    ChatEngineConfig,
    ContextWindowManager,
    parse_mode_directive,
    parse_model_output,
    should_deep_think,
)
from aaip.inference.session_store import ChatSession, SessionStore
from aaip.tools.dispatcher import AAIPToolDispatcher
from aaip.tools.parser import format_tool_response_xml, parse_assistant_turn
from aaip.tools.schemas import AAIP_TOOLS_OPENAI_SPEC

MAX_TOOL_ROUNDS: Final[int] = 4

_DIGIT_TRANS = str.maketrans(
    {
        "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
        "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
        "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
        "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
        "×": "*", "÷": "/", "−": "-", "–": "-", "—": "-",
        "٫": ".", "٬": "",
    }
)

_GREETING_RE = re.compile(
    r"^\s*(سلام|درود|خوبی|حالت چطوره|چه خبر|صبح بخیر|شب بخیر|عصر بخیر|ممنون|مرسی|متشکرم|خداحافظ|بای|hi|hello|hey|thanks)\b",
    re.IGNORECASE,
)

_HISTORY_QUERY_RE = re.compile(
    r"(خلاصه\s*(?:گفتگو|مکالمه|چت|بحث)|تا\s*اینجا\s*(?:چی|چه)|نوبت\s*قبلی|سوال\s*قبلی|قبلاً\s*چی|حافظه\s*گفتگو|چند\s*نوبت)",
    re.IGNORECASE,
)

_RECONCILE_INTENT_RE = re.compile(
    r"(تطبیق|تناقض|مقایسه\s*منابع|کدام\s*(?:درست|به‌روز|معتبر)|سند\s*داخلی.*?(?:وب|اینترنت)|reconcile|conflict)",
    re.IGNORECASE,
)

# Direct allowlisted calculator function calls inside user text
_DIRECT_FUNC_CALL_RE = re.compile(
    r"\b(vat|discount|pct_change|compound|convert|solve|simplify|expand|factor|diff|integrate|"
    r"to_gregorian|to_jalali|is_jalali_leap|mean|median|stdev|pstdev|variance|pvariance|"
    r"sqrt|cbrt|factorial|comb|perm|gcd|lcm|log|log10|log2|ln|sin|cos|tan|exp)\s*\([^()\n]{1,180}\)",
    re.IGNORECASE,
)

# Jalali / Gregorian date conversion intents
_JALALI_TO_GREG_RE = re.compile(
    r"(?:تبدیل|معادل|تاریخ)?.*?(1[34]\d{2})[/\-](\d{1,2})[/\-](\d{1,2}).*?(?:میلادی|gregorian)",
    re.IGNORECASE,
)
_GREG_TO_JALALI_RE = re.compile(
    r"(?:تبدیل|معادل|تاریخ)?.*?((?:19|20)\d{2})[/\-](\d{1,2})[/\-](\d{1,2}).*?(?:شمسی|جلالی|jalali|shamsi)",
    re.IGNORECASE,
)
_LEAP_YEAR_RE = re.compile(
    r"(?:کبیسه|leap).*?(1[34]\d{2})|(1[34]\d{2}).*?(?:کبیسه|leap)",
    re.IGNORECASE,
)

# Explicit algebraic equation like `2*x + 5 = 17` or `2x - 8 = 10`
_EQUATION_RE = re.compile(
    r"(?<![A-Za-z0-9_])([0-9xXyYzZ\s\+\-\*/\^\(\)\.]{2,80}=[0-9xXyYzZ\s\+\-\*/\^\(\)\.]{1,60})(?![A-Za-z0-9_])"
)

# Persian/English unit conversion pattern e.g. "100 کیلومتر چند مایل" or "30 سانتی گراد به فارنهایت"
_UNIT_ALIASES: Final[dict[str, str]] = {
    "کیلومتر": "km", "km": "km",
    "مایل": "mile", "mile": "mile", "miles": "mile",
    "متر": "m", "سانتی‌متر": "cm", "سانتیمتر": "cm", "اینچ": "inch", "فوت": "ft",
    "کیلوگرم": "kg", "kg": "kg", "گرم": "g", "پوند": "lb", "lb": "lb",
    "تومان": "toman", "ریال": "rial",
    "گیگابایت": "gb", "gb": "gb", "مگابایت": "mb", "mb": "mb", "ترابایت": "tb", "tb": "tb",
    "سانتی‌گراد": "c", "سانتیگراد": "c", "سلسیوس": "c", "celsius": "c",
    "فارنهایت": "f", "fahrenheit": "f", "کلوین": "k", "kelvin": "k",
}
_UNIT_WORDS_PAT = "|".join(sorted((re.escape(k) for k in _UNIT_ALIASES), key=len, reverse=True))
_UNIT_CONVERT_RE = re.compile(
    rf"(-?\d[\d,]*(?:\.\d+)?)\s*(?:درجه\s*)?(هزار|میلیون|میلیارد)?\s*({_UNIT_WORDS_PAT})\s*"
    rf"(?:چند|به|معادل|در|to|in)\s*(?:درجه\s*)?({_UNIT_WORDS_PAT})",
    re.IGNORECASE,
)

# VAT / percentage word problem e.g. "43 میلیون تومان با 10 درصد مالیات"
_VAT_WORD_RE = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(هزار|میلیون|میلیارد)?\s*(?:تومان|ریال|دلار)?\s*"
    r"(?:با|به‌علاوه|به\s*اضافه)\s*(\d+(?:\.\d+)?)\s*(?:درصد|%|٪)\s*(?:مالیات|ارزش\s*افزوده|vat)",
    re.IGNORECASE,
)
_PCT_OF_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:درصد|%|٪)\s*(?:از|of)\s*(\d[\d,]*(?:\.\d+)?)\s*(هزار|میلیون|میلیارد)?",
    re.IGNORECASE,
)

# Standalone or inline arithmetic expression with at least one binary math operator (not version/date hyphens)
_PURE_ARITH_RE = re.compile(
    r"(?<![A-Za-z0-9_/\-])"
    r"(\(?\s*-?\d[\d,]*(?:\.\d+)?\s*%?(?:\s*[\+\*/\^]\s*|\s+\-\s+|\s*\-\s*(?=\d+\s*[\+\-\*/\^=\)])|\s*\-\s*(?=\())"
    r"[0-9\s\+\-\*/\^\(\)\.,%]+)"
    r"(?![A-Za-z0-9_])"
)

_MULT_WORD_VAL: Final[dict[str, float]] = {
    "هزار": 1_000,
    "میلیون": 1_000_000,
    "میلیارد": 1_000_000_000,
}

# Explicit two-source inline reconciliation split ("سند داخلی ... اما/ولی ... وب/اینترنت ...")
_INLINE_RAG_WEB_SPLIT_RE = re.compile(
    r"(?:سند\s*داخلی|سند\s*شرکت|RAG|آیین‌نامه|گزارش\s*داخلی)\s*(?:می‌?گوید|می‌?گه|نوشته|ذکر\s*کرده|:)?\s*(.{8,260}?)"
    r"\s*(?:اما|ولی|در\s*حالی\s*که|و)\s*"
    r"(?:منبع\s*وب|وب|اینترنت|سایت\s*رسمی|مستندات\s*جدید|خبر\s*جدید)\s*(?:می‌?گوید|می‌?گه|اعلام\s*کرده|نوشته|:)?\s*(.{8,260}?)(?:[.؟?!]|تطبیق|مقایسه|$)",
    re.IGNORECASE,
)


@dataclass
class TurnOptions:
    """Per-turn user controls wired directly to UI toggle switches."""

    mode: str = "auto"  # "auto" | "think" | "direct"
    enable_thinking: bool = True
    enable_rag: bool = True
    enable_web: bool = True
    enable_reconcile: bool = True
    enable_calculator: bool = True
    rag_hops: int = 2
    web_engines: list[str] | None = None

    def resolved_mode(self) -> str:
        if not self.enable_thinking:
            return "direct"
        return self.mode if self.mode in {"auto", "think", "direct"} else "auto"


def _normalize_implicit_mul(expr: str) -> str:
    """Turn `2x` -> `2*x` safely without breaking scientific notation like `1e5`."""
    return re.sub(r"(\d)\s*([xXyYzZ])\b", r"\1*\2", expr)


def extract_calculation_expression(user_text: str) -> str | None:
    """Extract a SafeCalculator-ready expression from Persian/English user text, or None.

    Counterexample-hardened: does NOT falsely trigger on model names (`Qwen2.5-0.5B`),
    plain prose dates (`در سال ۱۴۰۴`), or plain numbered lists.
    """
    raw = normalize_persian_text(user_text).translate(_DIGIT_TRANS).strip()
    if not raw:
        return None

    # 1. Explicit allowlisted calculator function call
    m_fn = _DIRECT_FUNC_CALL_RE.search(raw)
    if m_fn:
        return m_fn.group(0).strip()

    # 2. Jalali / Gregorian calendar conversions & leap year
    m_j2g = _JALALI_TO_GREG_RE.search(raw)
    if m_j2g:
        y, mo, d = int(m_j2g.group(1)), int(m_j2g.group(2)), int(m_j2g.group(3))
        return f"to_gregorian({y}, {mo}, {d})"

    m_g2j = _GREG_TO_JALALI_RE.search(raw)
    if m_g2j:
        y, mo, d = int(m_g2j.group(1)), int(m_g2j.group(2)), int(m_g2j.group(3))
        return f"to_jalali({y}, {mo}, {d})"

    m_leap = _LEAP_YEAR_RE.search(raw)
    if m_leap:
        year_str = m_leap.group(1) or m_leap.group(2)
        if year_str:
            return f"is_jalali_leap({int(year_str)})"

    # 3. Persian VAT / percentage problems
    m_vat = _VAT_WORD_RE.search(raw)
    if m_vat:
        base_val = float(m_vat.group(1).replace(",", ""))
        mult = _MULT_WORD_VAL.get((m_vat.group(2) or "").strip(), 1.0)
        rate = float(m_vat.group(3))
        amount = int(base_val * mult) if (base_val * mult).is_integer() else base_val * mult
        return f"vat({amount}, {rate})"

    m_pct = _PCT_OF_RE.search(raw)
    if m_pct:
        pct = float(m_pct.group(1))
        base_val = float(m_pct.group(2).replace(",", ""))
        mult = _MULT_WORD_VAL.get((m_pct.group(3) or "").strip(), 1.0)
        amount = int(base_val * mult) if (base_val * mult).is_integer() else base_val * mult
        return f"({amount}) * ({pct}%)"

    # 4. Unit conversion phrases
    m_unit = _UNIT_CONVERT_RE.search(raw)
    if m_unit:
        val = float(m_unit.group(1).replace(",", ""))
        mult = _MULT_WORD_VAL.get((m_unit.group(2) or "").strip(), 1.0)
        src_u = _UNIT_ALIASES[m_unit.group(3).lower()]
        dst_u = _UNIT_ALIASES[m_unit.group(4).lower()]
        if src_u != dst_u:
            final_val = int(val * mult) if (val * mult).is_integer() else val * mult
            return f"convert({final_val}, '{src_u}', '{dst_u}')"

    # 5. Algebraic equation (`2*x + 5 = 17` or `2x + 5 = 17`)
    m_eq = _EQUATION_RE.search(raw)
    if m_eq:
        eq_str = _normalize_implicit_mul(m_eq.group(1).strip())
        if any(ch in eq_str.lower() for ch in ("x", "y", "z")):
            return eq_str

    # 6. Pure arithmetic expression or inline arithmetic in prose
    # Quick check: entire input is a pure math expression (e.g. "43,000,000 * 1.09" or "250 - 75")
    if re.fullmatch(r"[\d\s\+\-\*/\^\(\)\.,%]+", raw) and re.search(r"[\+\-\*/\^%]", raw):
        # Reject standalone date-like strings `2025-03-21` or `1404-01-01`
        if not re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", raw):
            return raw

    m_arith = _PURE_ARITH_RE.search(raw)
    if m_arith:
        candidate = m_arith.group(1).strip(" .,")
        if re.search(r"[\+\*/\^%]|\s-\s", candidate) and re.search(r"\d", candidate):
            return candidate

    return None


def extract_inline_reconcile_pair(user_text: str) -> tuple[str, str] | None:
    """Detect when a user explicitly provides both an internal doc claim and a web claim inline."""
    norm = normalize_persian_text(user_text)
    m = _INLINE_RAG_WEB_SPLIT_RE.search(norm)
    if not m:
        return None
    rag_claim = m.group(1).strip(" :،؛.")
    web_claim = m.group(2).strip(" :،؛.")
    if len(rag_claim) >= 6 and len(web_claim) >= 6:
        return rag_claim, web_claim
    return None


def _is_pure_math_prompt(user_text: str, calc_expr: str | None) -> bool:
    """True when the prompt is primarily a math/calendar/unit calculation (skip unnecessary web search)."""
    if not calc_expr:
        return False
    norm = normalize_persian_text(user_text).translate(_DIGIT_TRANS).strip()
    # If user explicitly mentions web/docs/reconciliation, keep web/RAG active too
    if re.search(r"(وب|اینترنت|سند|اسناد|تطبیق|منبع|جستجو|rag|web|search)", norm, re.IGNORECASE):
        return False
    return len(norm) <= 180


def _chunk_text_for_stream(text: str, chunk_size: int = 28) -> list[str]:
    """Split text into natural word-boundary streaming chunks preserving newlines."""
    if not text:
        return []
    tokens = re.findall(r"\S+\s*|\n+", text)
    chunks: list[str] = []
    buf = ""
    for tok in tokens:
        if len(buf) + len(tok) > chunk_size and buf:
            chunks.append(buf)
            buf = tok
        else:
            buf += tok
    if buf:
        chunks.append(buf)
    return chunks


def _format_persian_number_hint(calc_payload: dict[str, Any]) -> str:
    res = str(calc_payload.get("result", ""))
    num = calc_payload.get("numeric_value")
    if isinstance(num, int) and abs(num) >= 1000:
        return f"`{num:,}`"
    if isinstance(num, float) and abs(num) >= 1000:
        return f"`{num:,.4f}".rstrip("0").rstrip(".") + "`"
    return f"`{res}`"


def _filtered_tool_schemas(options: TurnOptions) -> list[dict[str, Any]]:
    """Return ONLY tool schemas currently enabled by the user's UI toggles."""
    allowed: set[str] = set()
    if options.enable_rag:
        allowed.add("rag_search")
    if options.enable_web:
        allowed.add("web_search")
    if options.enable_reconcile:
        allowed.add("reconcile_facts")
    if options.enable_calculator:
        allowed.add("calculate")
    return [s for s in AAIP_TOOLS_OPENAI_SPEC if s["function"]["name"] in allowed]


class OpenAICompatibleAsyncBackend:
    """Async OpenAI-compatible Chat Completions backend (vLLM / OpenRouter / HF Endpoint)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or ""
        self.timeout = timeout

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.6,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            return resp.json()


class AAIPAgentOrchestrator:
    """Full-stack async SSE orchestrator unifying AAIP Phases 1–5."""

    def __init__(
        self,
        *,
        session_store: SessionStore,
        dispatcher: AAIPToolDispatcher,
        chat_config: ChatEngineConfig | None = None,
        backend_mode: str = "auto",
        openai_backend: OpenAICompatibleAsyncBackend | None = None,
        hf_backend: Any | None = None,
        rag_cache_ttl: float = 300.0,
        web_cache_ttl: float = 90.0,
        cache_max_entries: int = 64,
    ) -> None:
        self.session_store = session_store
        self.dispatcher = dispatcher
        self.cfg = chat_config or ChatEngineConfig()
        self.context_mgr = ContextWindowManager(self.cfg)
        self.openai_backend = openai_backend
        self.hf_backend = hf_backend
        self.backend_mode = self._resolve_backend_mode(backend_mode)
        self.rag_cache = BoundedTTLCache(max_entries=cache_max_entries, ttl_seconds=rag_cache_ttl)
        self.web_cache = BoundedTTLCache(max_entries=cache_max_entries, ttl_seconds=web_cache_ttl)

    def invalidate_rag_cache(self) -> int:
        """Clear cached RAG lookups immediately after document upload or deletion."""
        return self.rag_cache.clear()

    def cache_stats(self) -> dict[str, Any]:
        return {
            "rag": self.rag_cache.stats(),
            "web": self.web_cache.stats(),
        }

    def _resolve_backend_mode(self, requested: str) -> str:
        req = (requested or "auto").strip().lower()
        if req == "openai_compatible" and self.openai_backend is not None:
            return "openai_compatible"
        if req in {"huggingface", "gguf"} and self.hf_backend is not None:
            return req
        if req == "auto":
            if self.openai_backend is not None:
                return "openai_compatible"
            if self.hf_backend is not None:
                return "gguf" if self.hf_backend.__class__.__name__.startswith("GGUF") else "huggingface"
        return "orchestrated"

    @classmethod
    def from_env(
        cls,
        *,
        session_store: SessionStore,
        dispatcher: AAIPToolDispatcher,
        chat_config: ChatEngineConfig | None = None,
    ) -> AAIPAgentOrchestrator:
        """Build orchestrator from environment variables cleanly (100%-online ready)."""
        requested = os.getenv("AAIP_BACKEND", "auto").strip().lower()
        openai_backend: OpenAICompatibleAsyncBackend | None = None
        hf_backend: Any | None = None

        base_url = os.getenv("AAIP_LLM_BASE_URL", "").strip()
        model_name = os.getenv("AAIP_LLM_MODEL", "").strip()
        api_key = os.getenv("AAIP_LLM_API_KEY", "").strip()
        if base_url and model_name and requested in {"auto", "openai_compatible"}:
            openai_backend = OpenAICompatibleAsyncBackend(
                base_url=base_url,
                model=model_name,
                api_key=api_key,
            )

        gguf_path = os.getenv("AAIP_GGUF_MODEL_PATH", "").strip()
        if gguf_path and requested in {"auto", "gguf"} and openai_backend is None:
            from aaip.inference.gguf_backend import GGUFGenerationBackend

            hf_backend = GGUFGenerationBackend(
                gguf_path,
                n_ctx=int(os.getenv("AAIP_GGUF_N_CTX", "4096")),
                n_gpu_layers=int(os.getenv("AAIP_GGUF_GPU_LAYERS", "0")),
            )

        hf_model_path = os.getenv("AAIP_MODEL_PATH", "").strip()
        hf_adapter_path = os.getenv("AAIP_ADAPTER_PATH", "").strip() or None
        if hf_model_path and requested in {"auto", "huggingface"} and openai_backend is None and hf_backend is None:
            from aaip.inference.chat_engine import HuggingFaceGenerationBackend

            hf_backend = HuggingFaceGenerationBackend(
                hf_model_path,
                adapter_path=hf_adapter_path,
            )

        return cls(
            session_store=session_store,
            dispatcher=dispatcher,
            chat_config=chat_config,
            backend_mode=requested,
            openai_backend=openai_backend,
            hf_backend=hf_backend,
        )

    async def _execute_tool_with_cache(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """Dispatch tool call using bounded LRU+TTL cache for deterministic RAG/Web queries."""
        cache: BoundedTTLCache | None = None
        cache_key = ""
        if tool_name == "rag_search":
            cache = self.rag_cache
            cache_key = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
        elif tool_name == "web_search":
            cache = self.web_cache
            cache_key = json.dumps(arguments, sort_keys=True, ensure_ascii=False)

        if cache is not None:
            cached = cache.get(cache_key)
            if cached is not None:
                return cached

        payload = await self.dispatcher.execute(tool_name, arguments)
        if cache is not None and payload.get("status") == "ok":
            cache.set(cache_key, payload)
        return payload

    async def _run_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Execute one tool via `AAIPToolDispatcher` and return `(start_evt, end_evt, payload)`."""
        call_id = f"tc_{uuid.uuid4().hex[:8]}"
        start_evt = {
            "event": "tool_call",
            "data": {
                "call_id": call_id,
                "tool": tool_name,
                "arguments": arguments,
                "status": "running",
            },
        }
        t0 = time.perf_counter()
        try:
            payload = await self._execute_tool_with_cache(tool_name, arguments)
            duration_ms = round((time.perf_counter() - t0) * 1000, 1)
            ok = payload.get("status") != "error"
            end_evt = {
                "event": "tool_call",
                "data": {
                    "call_id": call_id,
                    "tool": tool_name,
                    "arguments": arguments,
                    "status": "completed" if ok else "error",
                    "duration_ms": duration_ms,
                    "summary": self._summarize_tool_payload(tool_name, payload),
                },
            }
            return start_evt, end_evt, payload
        except Exception as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000, 1)
            err_payload = {"status": "error", "tool": tool_name, "error": str(exc)}
            end_evt = {
                "event": "tool_call",
                "data": {
                    "call_id": call_id,
                    "tool": tool_name,
                    "arguments": arguments,
                    "status": "error",
                    "duration_ms": duration_ms,
                    "summary": f"خطا در اجرای ابزار: {exc}",
                },
            }
            return start_evt, end_evt, err_payload

    @staticmethod
    def _summarize_tool_payload(tool_name: str, payload: dict[str, Any]) -> str:
        if payload.get("status") == "error":
            return str(payload.get("error") or payload.get("errors") or "خطا")
        if tool_name == "rag_search":
            hits = payload.get("hits") or []
            hops = payload.get("hops_executed", 1)
            return f"{len(hits)} سند مرتبط ({hops} گام)"
        if tool_name == "web_search":
            res = payload.get("results") or []
            engines = len(payload.get("engines_queried") or [])
            return f"{len(res)} نتیجه وب از {engines} موتور"
        if tool_name == "reconcile_facts":
            return str(payload.get("verdict") or payload.get("status") or "بررسی شد")
        if tool_name == "calculate":
            return f"نتیجه: {payload.get('result', '')}"
        return "تکمیل شد"

    async def stream_turn(
        self,
        session: ChatSession,
        user_input: str,
        *,
        options: TurnOptions | None = None,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Execute one continuous Persian chat turn and yield typed SSE event dicts."""
        opts = options or TurnOptions()
        normalized_raw = normalize_persian_text(user_input)
        cleaned_input, resolved_mode = parse_mode_directive(
            normalized_raw,
            default_mode=opts.resolved_mode(),
        )
        if not cleaned_input:
            yield {
                "event": "error",
                "data": {
                    "code": "empty_message",
                    "message": "پیام کاربر نمی‌تواند خالی باشد.",
                },
            }
            return

        # Respect explicit inline `/think` directive even if UI toggle was off, and `/no_think` even if on.
        # When `mode == "auto"` with `enable_thinking=True`, activate transparent reasoning whenever
        # the prompt is analytical OR will invoke any AAIP tool (never on plain greetings).
        is_simple_greeting = bool(_GREETING_RE.match(cleaned_input)) and len(cleaned_input) <= 45
        has_any_tool_enabled = (
            opts.enable_rag or opts.enable_web or opts.enable_reconcile or opts.enable_calculator
        )
        if resolved_mode == "direct":
            deep_think = False
        elif resolved_mode == "think":
            deep_think = True
        else:
            deep_think = should_deep_think(cleaned_input, mode="auto") or (
                opts.enable_thinking and has_any_tool_enabled and not is_simple_greeting
            )
        messages, est_tokens, was_summarized = self.context_mgr.build_messages(
            session,
            cleaned_input,
            deep_think=deep_think,
        )

        next_turn_id = len(session.turns) + 1
        yield {
            "event": "session",
            "data": {
                "session_id": session.session_id,
                "title": session.title,
                "turn_id": next_turn_id,
                "backend_mode": self.backend_mode,
                "thinking_mode_used": deep_think,
                "estimated_prompt_tokens": est_tokens,
                "context_was_summarized": was_summarized,
            },
        }

        if self.backend_mode == "openai_compatible" and self.openai_backend is not None:
            gen = self._run_openai_tool_loop(
                session=session,
                cleaned_input=cleaned_input,
                messages=messages,
                options=opts,
                deep_think=deep_think,
                est_tokens=est_tokens,
                was_summarized=was_summarized,
                resolved_mode=resolved_mode,
                is_disconnected=is_disconnected,
            )
        elif self.backend_mode in {"huggingface", "gguf"} and self.hf_backend is not None:
            gen = self._run_huggingface_tool_loop(
                session=session,
                cleaned_input=cleaned_input,
                messages=messages,
                options=opts,
                deep_think=deep_think,
                est_tokens=est_tokens,
                was_summarized=was_summarized,
                resolved_mode=resolved_mode,
                is_disconnected=is_disconnected,
            )
        else:
            gen = self._run_orchestrated_turn(
                session=session,
                cleaned_input=cleaned_input,
                options=opts,
                deep_think=deep_think,
                est_tokens=est_tokens,
                was_summarized=was_summarized,
                resolved_mode=resolved_mode,
                is_disconnected=is_disconnected,
            )

        async for evt in gen:
            yield evt

    async def _run_orchestrated_turn(
        self,
        *,
        session: ChatSession,
        cleaned_input: str,
        options: TurnOptions,
        deep_think: bool,
        est_tokens: int,
        was_summarized: bool,
        resolved_mode: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Zero-GPU autonomous multi-tool execution streaming real Phase 3–5 results."""
        thinking_steps: list[str] = []
        tool_records: list[dict[str, Any]] = []
        rag_payload: dict[str, Any] | None = None
        web_payload: dict[str, Any] | None = None
        reconcile_payload: dict[str, Any] | None = None
        calc_payload: dict[str, Any] | None = None

        is_greeting = bool(_GREETING_RE.match(cleaned_input)) and len(cleaned_input) <= 45
        is_history_q = bool(_HISTORY_QUERY_RE.search(cleaned_input))
        calc_expr = extract_calculation_expression(cleaned_input) if options.enable_calculator else None
        inline_reconcile_pair = (
            extract_inline_reconcile_pair(cleaned_input) if options.enable_reconcile else None
        )
        pure_math = _is_pure_math_prompt(cleaned_input, calc_expr)
        has_rag_docs = self.dispatcher.rag_engine.num_chunks > 0

        async def _emit_think(line: str) -> AsyncGenerator[dict[str, Any], None]:
            if not deep_think:
                return
            thinking_steps.append(line)
            for chunk in _chunk_text_for_stream(line + "\n", chunk_size=36):
                yield {"event": "thinking", "data": {"delta": chunk, "done": False}}
                await asyncio.sleep(0)

        # Stage 1: Initial reasoning plan
        if deep_think:
            plan_parts: list[str] = []
            if calc_expr:
                plan_parts.append(f"محاسبه دقیق عبارت «{calc_expr}» در سندباکس امن AST/SymPy")
            if inline_reconcile_pair:
                plan_parts.append("تطبیق مستقیم دو روایت ارائه‌شده در پیام با موتور Reconciliation")
            if options.enable_rag and has_rag_docs and not is_greeting and not is_history_q and not pure_math:
                plan_parts.append(f"جستجوی ترکیبی RAG عمیق فارسی ({options.rag_hops} گام)")
            if options.enable_web and not is_greeting and not is_history_q and not pure_math and not inline_reconcile_pair:
                plan_parts.append("جستجوی موازی چندموتوره در وب")
            if not plan_parts:
                plan_parts.append("پاسخ مستقیم فارسی با تکیه بر حافظه گفتگو")
            plan_line = f"۱. تحلیل پرسش کاربر و برنامه اجرا: {' ← '.join(plan_parts)}."
            async for evt in _emit_think(plan_line):
                yield evt

        if is_disconnected and await is_disconnected():
            return

        # Stage 2: Safe Calculator execution (if math/date/unit/equation detected)
        if calc_expr and options.enable_calculator:
            s_evt, e_evt, calc_payload = await self._run_tool(
                "calculate", {"expression": calc_expr, "precision": 6}
            )
            yield s_evt
            yield e_evt
            tool_records.append(e_evt["data"])
            yield {"event": "calculation", "data": calc_payload}
            if calc_payload.get("status") == "ok":
                async for evt in _emit_think(
                    f"۲. ماشین‌حساب امن عبارت `{calc_expr}` را با نتیجه دقیق `{calc_payload.get('result')}` حل کرد."
                ):
                    yield evt
            else:
                async for evt in _emit_think(
                    f"۲. ماشین‌حساب امن خطا برگرداند: {calc_payload.get('error')}."
                ):
                    yield evt

        if is_disconnected and await is_disconnected():
            return

        # Stage 3: Deep Hybrid Persian RAG & Multi-Engine Web Search (run concurrently when both apply!)
        should_run_rag = bool(
            options.enable_rag
            and has_rag_docs
            and not is_greeting
            and not is_history_q
            and not pure_math
            and not inline_reconcile_pair
        )
        should_run_web = bool(
            options.enable_web
            and not is_greeting
            and not is_history_q
            and not pure_math
            and not inline_reconcile_pair
        )

        rag_hops_clamped = max(1, min(3, int(options.rag_hops or 1)))
        if should_run_rag and should_run_web:
            rag_args: dict[str, Any] = {
                "query": cleaned_input,
                "top_k": 5,
                "hops": rag_hops_clamped,
            }
            web_args: dict[str, Any] = {"query": cleaned_input, "max_results": 5}
            if options.web_engines:
                web_args["engines"] = options.web_engines

            rag_call_id = f"tc_{uuid.uuid4().hex[:8]}"
            web_call_id = f"tc_{uuid.uuid4().hex[:8]}"
            yield {
                "event": "tool_call",
                "data": {"call_id": rag_call_id, "tool": "rag_search", "arguments": rag_args, "status": "running"},
            }
            yield {
                "event": "tool_call",
                "data": {"call_id": web_call_id, "tool": "web_search", "arguments": web_args, "status": "running"},
            }

            t0 = time.perf_counter()
            rag_res, web_res = await asyncio.gather(
                self._execute_tool_with_cache("rag_search", rag_args),
                self._execute_tool_with_cache("web_search", web_args),
                return_exceptions=True,
            )
            dur_ms = round((time.perf_counter() - t0) * 1000, 1)

            rag_payload = (
                rag_res if isinstance(rag_res, dict) else {"status": "error", "error": str(rag_res), "hits": []}
            )
            web_payload = (
                web_res if isinstance(web_res, dict) else {"status": "error", "error": str(web_res), "results": []}
            )

            rag_end = {
                "call_id": rag_call_id,
                "tool": "rag_search",
                "arguments": rag_args,
                "status": "completed" if rag_payload.get("status") != "error" else "error",
                "duration_ms": dur_ms,
                "summary": self._summarize_tool_payload("rag_search", rag_payload),
            }
            web_end = {
                "call_id": web_call_id,
                "tool": "web_search",
                "arguments": web_args,
                "status": "completed" if web_payload.get("status") != "error" else "error",
                "duration_ms": dur_ms,
                "summary": self._summarize_tool_payload("web_search", web_payload),
            }
            tool_records.extend([rag_end, web_end])
            yield {"event": "tool_call", "data": rag_end}
            yield {"event": "tool_call", "data": web_end}
            yield {"event": "rag_sources", "data": rag_payload}
            yield {"event": "web_sources", "data": web_payload}
        else:
            if should_run_rag:
                s_evt, e_evt, rag_payload = await self._run_tool(
                    "rag_search",
                    {"query": cleaned_input, "top_k": 5, "hops": rag_hops_clamped},
                )
                yield s_evt
                yield e_evt
                tool_records.append(e_evt["data"])
                yield {"event": "rag_sources", "data": rag_payload}

            if should_run_web:
                web_args_only: dict[str, Any] = {"query": cleaned_input, "max_results": 5}
                if options.web_engines:
                    web_args_only["engines"] = options.web_engines
                s_evt, e_evt, web_payload = await self._run_tool("web_search", web_args_only)
                yield s_evt
                yield e_evt
                tool_records.append(e_evt["data"])
                yield {"event": "web_sources", "data": web_payload}

        rag_hits = (rag_payload or {}).get("hits") or []
        web_hits = (web_payload or {}).get("results") or []

        if rag_payload is not None:
            async for evt in _emit_think(
                f"• بررسی پایگاه دانش داخلی (RAG): {len(rag_hits)} قطعه مرتبط در {rag_payload.get('hops_executed', 1)} گام بازیابی شد."
            ):
                yield evt
        elif options.enable_rag and not has_rag_docs and not is_greeting and not pure_math and not inline_reconcile_pair:
            async for evt in _emit_think(
                "• پایگاه دانش RAG در حال حاضر خالی است؛ در صورت نیاز کاربر می‌تواند از نوار کناری سند آپلود کند."
            ):
                yield evt

        if web_payload is not None:
            async for evt in _emit_think(
                f"• جستجوی چندموتوره وب: {len(web_hits)} نتیجه معتبر از موتورهای {', '.join(web_payload.get('engines_queried') or [])} جمع‌آوری شد."
            ):
                yield evt

        if is_disconnected and await is_disconnected():
            return

        # Stage 4: Multi-source Information Reconciliation
        if options.enable_reconcile:
            rag_ev_list: list[str] = []
            web_ev_list: list[str] = []

            if inline_reconcile_pair is not None:
                rag_ev_list = [inline_reconcile_pair[0]]
                web_ev_list = [inline_reconcile_pair[1]]
            elif rag_hits and web_hits:
                rag_ev_list = [
                    f"[{h.get('id')}] ({h.get('source', '')}): {str(h.get('text', ''))[:260]}"
                    for h in rag_hits[:3]
                ]
                web_ev_list = [
                    f"[{w.get('id')}] ({w.get('domain', '')} {w.get('published_at') or ''}): "
                    f"{w.get('title', '')} — {str(w.get('snippet', ''))[:260]}"
                    for w in web_hits[:3]
                ]

            if rag_ev_list and web_ev_list:
                s_evt, e_evt, reconcile_payload = await self._run_tool(
                    "reconcile_facts",
                    {
                        "claim": cleaned_input[:240],
                        "rag_evidence": rag_ev_list,
                        "web_evidence": web_ev_list,
                    },
                )
                yield s_evt
                yield e_evt
                tool_records.append(e_evt["data"])
                yield {"event": "reconciliation", "data": reconcile_payload}
                async for evt in _emit_think(
                    f"• نتیجه موتور تطبیق اطلاعات: وضعیت `{reconcile_payload.get('status')}` "
                    f"(حکم `{reconcile_payload.get('verdict')}`) — {reconcile_payload.get('summary', '')}"
                ):
                    yield evt

        # Close thinking stream
        if deep_think:
            async for evt in _emit_think("• جمع‌بندی نهایی: تدوین پاسخ شفاف، مستند و بدون حدس به زبان فارسی."):
                yield evt
            yield {"event": "thinking", "data": {"delta": "", "done": True}}

        if is_disconnected and await is_disconnected():
            return

        # Stage 5: Synthesize grounded Persian answer
        answer_text = self._compose_orchestrated_persian_answer(
            session=session,
            cleaned_input=cleaned_input,
            is_greeting=is_greeting,
            is_history_q=is_history_q,
            options=options,
            has_rag_docs=has_rag_docs,
            calc_payload=calc_payload,
            rag_payload=rag_payload,
            web_payload=web_payload,
            reconcile_payload=reconcile_payload,
        )
        answer_text = normalize_persian_text(answer_text)
        thinking_text = normalize_persian_text("\n".join(thinking_steps)) if thinking_steps else None

        for chunk in _chunk_text_for_stream(answer_text, chunk_size=32):
            if is_disconnected and await is_disconnected():
                return
            yield {"event": "answer", "data": {"delta": chunk, "done": False}}
            await asyncio.sleep(0)
        yield {"event": "answer", "data": {"delta": "", "done": True}}

        # Persist turn with strict thinking/answer separation (Qwen multi-turn rule!)
        turn = session.add_turn(
            user_text=cleaned_input,
            assistant_answer=answer_text,
            assistant_thinking=thinking_text,
            thinking_mode_used=deep_think,
            thinking_truncated=False,
            metadata={
                "resolved_mode": resolved_mode,
                "backend_mode": self.backend_mode,
                "estimated_prompt_tokens": est_tokens,
                "context_was_summarized": was_summarized,
                "tool_calls": tool_records,
                "rag_sources": rag_payload,
                "web_sources": web_payload,
                "reconciliation": reconcile_payload,
                "calculation": calc_payload,
            },
        )
        self.session_store.save(session)

        yield {
            "event": "done",
            "data": {
                "session_id": session.session_id,
                "turn_id": turn.turn_id,
                "title": session.title,
                "thinking_truncated": False,
                "context_was_summarized": was_summarized,
                "estimated_prompt_tokens": est_tokens,
                "tool_count": len(tool_records),
            },
        }

    def _compose_orchestrated_persian_answer(
        self,
        *,
        session: ChatSession,
        cleaned_input: str,
        is_greeting: bool,
        is_history_q: bool,
        options: TurnOptions,
        has_rag_docs: bool,
        calc_payload: dict[str, Any] | None,
        rag_payload: dict[str, Any] | None,
        web_payload: dict[str, Any] | None,
        reconcile_payload: dict[str, Any] | None,
    ) -> str:
        """Compose a grounded, citation-rich, zero-hallucination Persian response."""
        sections: list[str] = []

        # 1. Greeting
        if is_greeting:
            doc_count = self.dispatcher.rag_engine.num_chunks
            kb_note = (
                f"در حال حاضر **{doc_count} قطعه** در پایگاه دانش RAG شما نمایه‌سازی شده است."
                if doc_count > 0
                else "می‌توانید از نوار کناری اسناد فارسی یا انگلیسی خود را در **RAG** آپلود کنید."
            )
            return (
                "سلام! من **AAIP** هستم؛ دستیار هوش مصنوعی فارسی با قابلیت تفکر عمیق، جستجوی عمیق در اسناد (RAG)، "
                "جستجوی چندموتوره در وب، تطبیق اطلاعات و محاسبات دقیق.\n\n"
                f"{kb_note} سوال یا درخواست خود را بنویسید تا مرحله‌به‌مرحله بررسی کنم."
            )

        # 2. Conversation memory / summary query
        if is_history_q:
            if not session.turns:
                return "این نخستین نوبت این گفتگو است و هنوز پیام قبلی ثبت نشده است."
            lines = [f"تا این لحظه **{len(session.turns)} نوبت قبلی** در این گفتگو ثبت شده است:"]
            if session.memory_summary:
                lines.append(f"\n**خلاصه فشرده نوبت‌های قدیمی‌تر:**\n{session.memory_summary}")
            lines.append("\n**آخرین نوبت‌های گفتگو:**")
            for t in session.turns[-4:]:
                u_short = " ".join(t.user_text.split())[:100]
                a_short = " ".join(t.assistant_answer.split())[:140]
                lines.append(f"- **نوبت {t.turn_id}** — پرسش: «{u_short}» | پاسخ: {a_short}…")
            return "\n".join(lines)

        # 3. Safe Calculator output
        if calc_payload is not None:
            if calc_payload.get("status") == "ok":
                expr = calc_payload.get("expression", "")
                res_str = calc_payload.get("result", "")
                hint = _format_persian_number_hint(calc_payload)
                exact = calc_payload.get("exact", "")
                calc_lines = [
                    "### نتیجه محاسبه دقیق",
                    f"- **عبارت:** `{expr}`",
                    f"- **پاسخ:** {hint} (`{res_str}`)",
                ]
                if exact and exact != res_str:
                    calc_lines.append(f"- **مقدار دقیق نمادین/کامل:** `{exact}`")
                sections.append("\n".join(calc_lines))
            else:
                sections.append(
                    f"### خطای ماشین‌حساب امن\nعبارت `{calc_payload.get('expression', '')}` قابل محاسبه یا مجاز نبود: "
                    f"**{calc_payload.get('error', 'خطای نامشخص')}**."
                )

        # 4. Reconciliation Report (highest priority when conflicts/updates exist)
        if reconcile_payload is not None and reconcile_payload.get("status") != "error":
            verdict = reconcile_payload.get("verdict", "")
            summary = reconcile_payload.get("summary", "")
            instruction = reconcile_payload.get("resolution_instruction", "")
            preferred = reconcile_payload.get("preferred_source")
            pref_fa = {
                "rag": "اسناد داخلی (RAG)",
                "web": "منابع به‌روز وب",
                "both": "هر دو منبع (هم‌راستا)",
                None: "نیازمند بررسی انسانی / شواهد بیشتر",
            }.get(preferred, str(preferred))

            rec_lines = [
                "### گزارش تطبیق اطلاعات (RAG + وب)",
                f"- **حکم تطبیق:** `{verdict}` ({reconcile_payload.get('status', '')})",
                f"- **مرجع پیشنهادی:** **{pref_fa}**",
                f"- **جمع‌بندی:** {summary}",
            ]
            if instruction:
                rec_lines.append(f"- **راهنمای تصمیم‌گیری:** {instruction}")
            discrepancies = reconcile_payload.get("discrepancies") or []
            if discrepancies:
                rec_lines.append("- **موارد اختلاف کشف‌شده:**")
                for d in discrepancies[:3]:
                    rec_lines.append(f"  - {d}")
            sections.append("\n".join(rec_lines))

        # 5. Deep Hybrid RAG grounded synthesis
        rag_hits = (rag_payload or {}).get("hits") or []
        if rag_payload is not None:
            if rag_hits:
                rag_lines = ["### یافته‌های اسناد داخلی (RAG عمیق)"]
                for h in rag_hits[:3]:
                    cid = h.get("id", "RAG")
                    src = h.get("source", "سند")
                    heading = h.get("heading", "")
                    snippet = " ".join(str(h.get("text", "")).split())[:300]
                    head_part = f" — بخش «{heading}»" if heading else ""
                    rag_lines.append(f"- **[{cid}]** از `{src}`{head_part}:\n  {snippet}")
                sections.append("\n".join(rag_lines))
            elif not (web_payload and (web_payload.get("results") or [])):
                sections.append(
                    "### بررسی پایگاه دانش (RAG)\n"
                    "در اسناد نمایه‌شده‌ی فعلی شواهد کافی با اطمینان بالا برای این پرسش یافت نشد. "
                    "برای جلوگیری از توهم، از حدس‌زدن خودداری می‌کنم."
                )

        # 6. Multi-Engine Web Meta-Search synthesis
        web_hits = (web_payload or {}).get("results") or []
        if web_payload is not None:
            if web_hits:
                web_lines = ["### یافته‌های جستجوی چندموتوره وب"]
                for w in web_hits[:3]:
                    cid = w.get("id", "WEB")
                    title = w.get("title", "بدون عنوان")
                    domain = w.get("domain", "")
                    snippet = " ".join(str(w.get("snippet", "")).split())[:260]
                    pub = f" · تاریخ: `{w['published_at']}`" if w.get("published_at") else ""
                    web_lines.append(f"- **[{cid}]** **{title}** (`{domain}`{pub}):\n  {snippet}")
                sections.append("\n".join(web_lines))
            elif not rag_hits and not calc_payload and not reconcile_payload:
                sections.append(
                    "### بررسی جستجوی وب\n"
                    "نتیجه معتبری از موتورهای جستجوی فعال برای این پرسش برنگشت. "
                    "می‌توانید پرسش را دقیق‌تر بنویسید یا سند مرتبط را در بخش RAG بارگذاری کنید."
                )

        if sections:
            return "\n\n".join(sections)

        # Fallback when all tools are toggled off or no tool triggered
        active_hint: list[str] = []
        if not options.enable_rag and not options.enable_web:
            active_hint.append("در حال حاضر هر دو ابزار **جستجوی RAG** و **جستجوی وب** غیرفعال هستند.")
        elif options.enable_rag and not has_rag_docs and not options.enable_web:
            active_hint.append("پایگاه دانش RAG هنوز خالی است و جستجوی وب نیز خاموش است.")

        follow_up = ""
        if session.turns:
            last_u = " ".join(session.turns[-1].user_text.split())[:90]
            follow_up = f"\n\n*(در ادامه گفتگوی قبلی درباره «{last_u}»)*"

        return (
            "پرسش شما دریافت شد. "
            + (" ".join(active_hint) + " " if active_hint else "")
            + "در حالت اجرای ابری بدون GPU (`orchestrated`)، برای دریافت پاسخ مستند می‌توانید:\n"
            "- سندی در بخش **پایگاه دانش RAG** آپلود کنید و گزینه «جستجوی RAG» را روشن بگذارید،\n"
            "- گزینه «جستجوی وب» را برای جستجوی زنده در ویکی‌پدیا/داک‌داک‌گو فعال کنید،\n"
            "- محاسبات ریاضی، معادلات، تبدیل واحد یا تاریخ جلالی بنویسید،\n"
            "- یا مدل فاین‌تیون‌شده `AAIP-Qwen2.5-0.5B` را از طریق متغیر `AAIP_MODEL_PATH` یا API متصل نمایید."
            + follow_up
        )

    async def _run_openai_tool_loop(
        self,
        *,
        session: ChatSession,
        cleaned_input: str,
        messages: list[dict[str, str]],
        options: TurnOptions,
        deep_think: bool,
        est_tokens: int,
        was_summarized: bool,
        resolved_mode: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Multi-round async tool-calling loop for OpenAI-compatible LLM backends."""
        assert self.openai_backend is not None
        conv_msgs: list[dict[str, Any]] = [dict(m) for m in messages]
        tools = _filtered_tool_schemas(options)
        tool_records: list[dict[str, Any]] = []
        rag_payload: dict[str, Any] | None = None
        web_payload: dict[str, Any] | None = None
        reconcile_payload: dict[str, Any] | None = None
        calc_payload: dict[str, Any] | None = None
        collected_thinking: list[str] = []
        final_answer = ""
        thinking_truncated = False

        for _round in range(MAX_TOOL_ROUNDS):
            if is_disconnected and await is_disconnected():
                return
            try:
                resp = await self.openai_backend.complete(
                    conv_msgs,
                    tools=tools if tools else None,
                    temperature=self.cfg.thinking_sampling.temperature if deep_think else self.cfg.direct_sampling.temperature,
                    max_tokens=self.cfg.thinking_sampling.max_new_tokens if deep_think else self.cfg.direct_sampling.max_new_tokens,
                )
            except Exception as exc:
                yield {
                    "event": "error",
                    "data": {
                        "code": "llm_backend_error",
                        "message": f"خطا در ارتباط با سرور مدل زبان: {exc}",
                    },
                }
                return

            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "")
            raw_tool_calls = msg.get("tool_calls") or []

            # Support BOTH OpenAI JSON tool_calls AND raw Qwen `<tool_call>` XML in content
            if raw_tool_calls:
                think_part, _, _ = parse_model_output(content)
                if think_part:
                    collected_thinking.append(think_part)
                    for chunk in _chunk_text_for_stream(think_part + "\n"):
                        yield {"event": "thinking", "data": {"delta": chunk, "done": False}}
                        await asyncio.sleep(0)

                conv_msgs.append(msg)
                for tc in raw_tool_calls:
                    fn = tc.get("function") or {}
                    t_name = str(fn.get("name") or "")
                    allowed_names = {s["function"]["name"] for s in tools}
                    if t_name not in allowed_names:
                        payload = {
                            "status": "error",
                            "error_code": "tool_disabled_by_user",
                            "error": f"ابزار {t_name} توسط کاربر غیرفعال شده است.",
                        }
                        conv_msgs.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id") or f"disabled_{uuid.uuid4().hex[:6]}",
                                "name": t_name,
                                "content": json.dumps(payload, ensure_ascii=False),
                            }
                        )
                        continue
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            t_args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            t_args = {}
                    elif isinstance(raw_args, dict):
                        t_args = raw_args
                    else:
                        t_args = {}

                    s_evt, e_evt, payload = await self._run_tool(t_name, t_args)
                    yield s_evt
                    yield e_evt
                    tool_records.append(e_evt["data"])
                    if t_name == "rag_search":
                        rag_payload = payload
                        yield {"event": "rag_sources", "data": payload}
                    elif t_name == "web_search":
                        web_payload = payload
                        yield {"event": "web_sources", "data": payload}
                    elif t_name == "reconcile_facts":
                        reconcile_payload = payload
                        yield {"event": "reconciliation", "data": payload}
                    elif t_name == "calculate":
                        calc_payload = payload
                        yield {"event": "calculation", "data": payload}

                    conv_msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or e_evt["data"]["call_id"],
                            "name": t_name,
                            "content": json.dumps(payload, ensure_ascii=False),
                        }
                    )
                continue

            parsed_turn = parse_assistant_turn(content, strict=False)
            if parsed_turn.thinking:
                collected_thinking.append(parsed_turn.thinking)
                for chunk in _chunk_text_for_stream(parsed_turn.thinking + "\n"):
                    yield {"event": "thinking", "data": {"delta": chunk, "done": False}}
                    await asyncio.sleep(0)

            if parsed_turn.has_tool_calls and tools:
                conv_msgs.append({"role": "assistant", "content": content})
                xml_responses: list[str] = []
                for tc in parsed_turn.tool_calls:
                    if not tc.is_valid or not tc.validation or not tc.validation.canonical_name:
                        err_obj = {"status": "error", "error": tc.parse_error or "invalid_tool_call"}
                        xml_responses.append(format_tool_response_xml(err_obj))
                        continue
                    t_name = tc.validation.canonical_name
                    allowed_names = {s["function"]["name"] for s in tools}
                    if t_name not in allowed_names:
                        xml_responses.append(
                            format_tool_response_xml(
                                {
                                    "status": "error",
                                    "error_code": "tool_disabled_by_user",
                                    "error": f"ابزار {t_name} توسط کاربر غیرفعال شده است.",
                                }
                            )
                        )
                        continue
                    t_args = tc.validation.normalized_arguments
                    s_evt, e_evt, payload = await self._run_tool(t_name, t_args)
                    yield s_evt
                    yield e_evt
                    tool_records.append(e_evt["data"])
                    if t_name == "rag_search":
                        rag_payload = payload
                        yield {"event": "rag_sources", "data": payload}
                    elif t_name == "web_search":
                        web_payload = payload
                        yield {"event": "web_sources", "data": payload}
                    elif t_name == "reconcile_facts":
                        reconcile_payload = payload
                        yield {"event": "reconciliation", "data": payload}
                    elif t_name == "calculate":
                        calc_payload = payload
                        yield {"event": "calculation", "data": payload}
                    xml_responses.append(format_tool_response_xml(payload))
                conv_msgs.append({"role": "user", "content": "\n".join(xml_responses)})
                continue

            think_final, ans_final, thinking_truncated = parse_model_output(content)
            if think_final and (not collected_thinking or collected_thinking[-1] != think_final):
                collected_thinking.append(think_final)
                for chunk in _chunk_text_for_stream(think_final):
                    yield {"event": "thinking", "data": {"delta": chunk, "done": False}}
                    await asyncio.sleep(0)
            final_answer = normalize_persian_text(ans_final)
            break

        if not final_answer:
            final_answer = (
                "اجرای ابزارها تکمیل شد اما مدل به سقف نوبت فراخوانی ابزار رسید. "
                "نتایج ابزارها در کارت‌های زیر نمایش داده شده‌اند."
            )

        if collected_thinking:
            yield {"event": "thinking", "data": {"delta": "", "done": True}}

        for chunk in _chunk_text_for_stream(final_answer):
            yield {"event": "answer", "data": {"delta": chunk, "done": False}}
            await asyncio.sleep(0)
        yield {"event": "answer", "data": {"delta": "", "done": True}}

        thinking_joined = normalize_persian_text("\n".join(collected_thinking)) if collected_thinking else None
        turn = session.add_turn(
            user_text=cleaned_input,
            assistant_answer=final_answer,
            assistant_thinking=thinking_joined,
            thinking_mode_used=deep_think,
            thinking_truncated=thinking_truncated,
            metadata={
                "resolved_mode": resolved_mode,
                "backend_mode": self.backend_mode,
                "estimated_prompt_tokens": est_tokens,
                "context_was_summarized": was_summarized,
                "tool_calls": tool_records,
                "rag_sources": rag_payload,
                "web_sources": web_payload,
                "reconciliation": reconcile_payload,
                "calculation": calc_payload,
            },
        )
        self.session_store.save(session)

        yield {
            "event": "done",
            "data": {
                "session_id": session.session_id,
                "turn_id": turn.turn_id,
                "title": session.title,
                "thinking_truncated": thinking_truncated,
                "context_was_summarized": was_summarized,
                "estimated_prompt_tokens": est_tokens,
                "tool_count": len(tool_records),
            },
        }

    async def _run_huggingface_tool_loop(
        self,
        *,
        session: ChatSession,
        cleaned_input: str,
        messages: list[dict[str, str]],
        options: TurnOptions,
        deep_think: bool,
        est_tokens: int,
        was_summarized: bool,
        resolved_mode: str,
        is_disconnected: Callable[[], Awaitable[bool]] | None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Run fine-tuned local/HF Qwen2.5-0.5B model in worker thread with `<tool_call>` loop."""
        conv_msgs = [dict(m) for m in messages]
        tools = _filtered_tool_schemas(options)
        sampling = self.cfg.thinking_sampling if deep_think else self.cfg.direct_sampling
        tool_records: list[dict[str, Any]] = []
        rag_payload: dict[str, Any] | None = None
        web_payload: dict[str, Any] | None = None
        reconcile_payload: dict[str, Any] | None = None
        calc_payload: dict[str, Any] | None = None
        collected_thinking: list[str] = []
        final_answer = ""
        thinking_truncated = False

        for round_idx in range(MAX_TOOL_ROUNDS):
            if is_disconnected and await is_disconnected():
                return
            use_prefill = bool(round_idx == 0 and deep_think and resolved_mode == "think" and self.cfg.prefill_think_tag)
            raw_output = await asyncio.to_thread(
                self.hf_backend.generate,
                conv_msgs,
                sampling=sampling,
                prefill_prefix="<think>\n" if use_prefill else "",
            )
            if use_prefill and not raw_output.strip().startswith("<think>"):
                raw_output = f"<think>\n{raw_output}"

            parsed = parse_assistant_turn(raw_output, strict=False)
            if parsed.thinking:
                collected_thinking.append(parsed.thinking)
                for chunk in _chunk_text_for_stream(parsed.thinking + "\n"):
                    yield {"event": "thinking", "data": {"delta": chunk, "done": False}}
                    await asyncio.sleep(0)

            if parsed.has_tool_calls and tools:
                conv_msgs.append({"role": "assistant", "content": raw_output})
                xml_responses: list[str] = []
                for tc in parsed.tool_calls:
                    if not tc.is_valid or not tc.validation or not tc.validation.canonical_name:
                        xml_responses.append(format_tool_response_xml({"status": "error", "error": tc.parse_error or "invalid"}))
                        continue
                    t_name = tc.validation.canonical_name
                    allowed_names = {s["function"]["name"] for s in tools}
                    if t_name not in allowed_names:
                        xml_responses.append(
                            format_tool_response_xml(
                                {
                                    "status": "error",
                                    "error_code": "tool_disabled_by_user",
                                    "error": f"ابزار {t_name} توسط کاربر غیرفعال شده است.",
                                }
                            )
                        )
                        continue
                    t_args = tc.validation.normalized_arguments
                    s_evt, e_evt, payload = await self._run_tool(t_name, t_args)
                    yield s_evt
                    yield e_evt
                    tool_records.append(e_evt["data"])
                    if t_name == "rag_search":
                        rag_payload = payload
                        yield {"event": "rag_sources", "data": payload}
                    elif t_name == "web_search":
                        web_payload = payload
                        yield {"event": "web_sources", "data": payload}
                    elif t_name == "reconcile_facts":
                        reconcile_payload = payload
                        yield {"event": "reconciliation", "data": payload}
                    elif t_name == "calculate":
                        calc_payload = payload
                        yield {"event": "calculation", "data": payload}
                    xml_responses.append(format_tool_response_xml(payload))
                conv_msgs.append({"role": "user", "content": "\n".join(xml_responses)})
                continue

            think_part, ans_part, thinking_truncated = parse_model_output(raw_output, prefilled_think=False)
            if think_part and (not collected_thinking or collected_thinking[-1] != think_part):
                collected_thinking.append(think_part)
                for chunk in _chunk_text_for_stream(think_part):
                    yield {"event": "thinking", "data": {"delta": chunk, "done": False}}
                    await asyncio.sleep(0)
            final_answer = normalize_persian_text(ans_part)
            break

        if not final_answer:
            final_answer = (
                "اجرای ابزارها تکمیل شد اما مدل به سقف نوبت فراخوانی ابزار رسید. "
                "نتایج ابزارها در کارت‌های زیر نمایش داده شده‌اند."
            )

        if collected_thinking:
            yield {"event": "thinking", "data": {"delta": "", "done": True}}

        for chunk in _chunk_text_for_stream(final_answer):
            yield {"event": "answer", "data": {"delta": chunk, "done": False}}
            await asyncio.sleep(0)
        yield {"event": "answer", "data": {"delta": "", "done": True}}

        thinking_joined = normalize_persian_text("\n".join(collected_thinking)) if collected_thinking else None
        turn = session.add_turn(
            user_text=cleaned_input,
            assistant_answer=final_answer,
            assistant_thinking=thinking_joined,
            thinking_mode_used=deep_think,
            thinking_truncated=thinking_truncated,
            metadata={
                "resolved_mode": resolved_mode,
                "backend_mode": self.backend_mode,
                "estimated_prompt_tokens": est_tokens,
                "context_was_summarized": was_summarized,
                "tool_calls": tool_records,
                "rag_sources": rag_payload,
                "web_sources": web_payload,
                "reconciliation": reconcile_payload,
                "calculation": calc_payload,
            },
        )
        self.session_store.save(session)

        yield {
            "event": "done",
            "data": {
                "session_id": session.session_id,
                "turn_id": turn.turn_id,
                "title": session.title,
                "thinking_truncated": thinking_truncated,
                "context_was_summarized": was_summarized,
                "estimated_prompt_tokens": est_tokens,
                "tool_count": len(tool_records),
            },
        }
