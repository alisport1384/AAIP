"""Unified Ultimate End-to-End Epistemic Runtime (Phases 0-9 Live Bridge).

Wires together every phase of `docs/14-compact-epistemic-master-plan.md` into one
32-bit & 64-bit compatible runtime service for FastAPI, CLI, HF Spaces, and local GGUF:
  - Phase 0: Frozen 6+1 JSON tool contracts (`allow_commit=False` outside Step 6) & SHA-256 lock verifier.
  - Phase 1: Dual-tier offline `bash` sandbox (`run_safe_bash`).
  - Phase 2: 6-group `MultiEngineSearchGateway` + SSRF-guarded BM25/PDF `read_webpage_safe`.
  - Phase 3: 32-bit-safe `DialecticalVault` (`SQLite3 FTS5 + Float16 BLOB`) + single-writer `VaultCommitQueue`.
  - Phase 4: Continuous 15-step `Stop/Play` agent loop (`run_epistemic_agent_turn`) + all 4 Qwen guards.
  - Phase 6/7: Dual-role model routing (`AAIP-Epistemic-Core` vs unmerged `Adversarial-DoRA r=8`) across
               32-bit `llama-server`, 64-bit `vLLM/SGLang`, local `transformers+PEFT`, or deterministic fallback.
  - Phase 8/9: 6-Step Binary Discovery (`run_binary_discovery`) with Short-Circuit Cache (>0.85),
               deterministic `<v_quote>` verifier, Swap-Averaged Arbiter, Epistemic Value Filter,
               and Dry-Run / Live unlock gate.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import re
import struct
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, Awaitable, Callable

from aaip.data.epistemic_dataset_builder import (
    ADVERSARIAL_CRITIC_SYSTEM_PROMPT,
    EPISTEMIC_CORE_SYSTEM_PROMPT,
)
from aaip.discovery.orchestrator import (
    DiscoveryResult,
    MirrorTurnOutput,
    ToolEvidenceRecord,
    run_binary_discovery,
    verify_v_quotes,
)
from aaip.eval.golden_eval_250 import verify_phase0_sha256_locks
from aaip.inference.agent_loop import (
    AgentStepOutput,
    AgentToolCall,
    AgentTurnResult,
    ReadOnlyToolDispatcher,
    run_epistemic_agent_turn,
    strip_think_blocks,
)
from aaip.tools.contracts import get_read_only_tools
from aaip.tools.sandbox_bash import run_safe_bash
from aaip.vault.dialectical_vault import DialecticalVault, VaultCommitQueue
from aaip.web.search_gateway import MultiEngineSearchGateway

_INLINE_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_URL_RE = re.compile(r"https?://[^\s<>\"']+")
_MATH_EXPR_RE = re.compile(r"(?:[0-9]+\s*[\+\-\*\/\^\(\)]+\s*[0-9]+|0\.1\s*\+\s*0\.2|factorial|\d+!)")
_SLUG_SANITIZE_RE = re.compile(r"[^a-z0-9_/]+")


def _sanitize_category_slug(raw: str | None) -> str:
    cleaned = _SLUG_SANITIZE_RE.sub("_", (raw or "").strip().lower()).strip("_/")
    if not cleaned:
        return "general/epistemic_discovery"
    if "/" not in cleaned:
        cleaned = f"general/{cleaned}"
    parts = [p.strip("_") or "topic" for p in cleaned.split("/")[:2]]
    return "/".join(parts)


def parse_inline_qwen_tool_calls(content: str) -> tuple[str, list[AgentToolCall]]:
    """Extract inline `<tool_call>{...}</tool_call>` blocks from raw Qwen text when server doesn't parse them."""
    calls: list[AgentToolCall] = []
    idx = 0
    for match in _INLINE_TOOL_CALL_RE.finditer(content or ""):
        raw = match.group(1).strip()
        idx += 1
        try:
            obj = json.loads(raw)
            name = str(obj.get("name", "")).strip()
            args = obj.get("arguments", {})
            if name:
                calls.append(
                    AgentToolCall(
                        call_id=f"inline_call_{idx}",
                        name=name,
                        raw_arguments=args if isinstance(args, (dict, str)) else json.dumps(args),
                    )
                )
        except json.JSONDecodeError:
            calls.append(
                AgentToolCall(
                    call_id=f"inline_call_{idx}",
                    name="__truncated__",
                    raw_arguments=raw,
                )
            )
    cleaned_content = _INLINE_TOOL_CALL_RE.sub("", content or "").strip()
    return cleaned_content, calls


# ---------------------------------------------------------------------------
# Dual-Role 32-Bit / 64-Bit LLM Backend Router
# ---------------------------------------------------------------------------


class EpistemicModelRouter:
    """Routes `core` vs `adversarial_dora` requests to llama-server/vLLM/PEFT or deterministic fallback."""

    def __init__(
        self,
        *,
        llm_base_url: str | None = None,
        adversarial_base_url: str | None = None,
        core_model_name: str | None = None,
        adversarial_model_name: str | None = None,
        api_key: str | None = None,
        timeout_sec: float = 90.0,
    ) -> None:
        self.llm_base_url = (llm_base_url or os.getenv("AAIP_LLM_BASE_URL", "")).strip().rstrip("/")
        self.adversarial_base_url = (
            adversarial_base_url
            or os.getenv("AAIP_ADVERSARIAL_LLM_BASE_URL", "")
            or self.llm_base_url
        ).strip().rstrip("/")
        self.core_model_name = (
            core_model_name or os.getenv("AAIP_CORE_MODEL", "aaip-epistemic-core")
        ).strip()
        self.adversarial_model_name = (
            adversarial_model_name
            or os.getenv("AAIP_ADVERSARIAL_MODEL", "aaip-adversarial-dora")
        ).strip()
        self.api_key = (api_key or os.getenv("AAIP_LLM_API_KEY", "EMPTY")).strip()
        self.timeout_sec = float(timeout_sec)

    @property
    def backend_mode(self) -> str:
        if self.llm_base_url:
            return "openai_compat"
        return "deterministic_fallback"

    def _post_openai_chat(
        self,
        *,
        base_url: str,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        endpoint = f"{base_url}/v1/chat/completions" if not base_url.endswith("/v1") else f"{base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    async def generate_step(
        self,
        messages: list[dict[str, Any]],
        *,
        role_profile: str = "core",  # "core" | "adversarial_dora"
        temperature: float = 0.2,
        max_tokens: int = 1024,
        include_read_only_tools: bool = True,
    ) -> AgentStepOutput:
        """Generate one step in either `core` or `adversarial_dora` role."""
        if self.backend_mode == "openai_compat":
            use_adv = role_profile == "adversarial_dora"
            base_url = self.adversarial_base_url if use_adv else self.llm_base_url
            model_name = self.adversarial_model_name if use_adv else self.core_model_name
            tools = get_read_only_tools() if include_read_only_tools else None
            raw = await asyncio.to_thread(
                self._post_openai_chat,
                base_url=base_url,
                model=model_name,
                messages=messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            choice = (raw.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "")
            finish_reason = str(choice.get("finish_reason") or "stop")
            tool_calls: list[AgentToolCall] = []

            for idx, tc in enumerate(msg.get("tool_calls") or [], start=1):
                fn = tc.get("function") or {}
                tool_calls.append(
                    AgentToolCall(
                        call_id=str(tc.get("id") or f"call_{idx}"),
                        name=str(fn.get("name") or ""),
                        raw_arguments=fn.get("arguments", "{}"),
                    )
                )

            if not tool_calls and "<tool_call>" in content:
                content, tool_calls = parse_inline_qwen_tool_calls(content)
                if tool_calls:
                    finish_reason = "tool_calls"

            return AgentStepOutput(
                content=content,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
            )

        # Deterministic real-tool fallback (runs offline on 32-bit/64-bit without any GPU server!)
        return self._deterministic_agent_step(messages, role_profile=role_profile)

    def _deterministic_agent_step(
        self,
        messages: list[dict[str, Any]],
        *,
        role_profile: str,
    ) -> AgentStepOutput:
        """Deterministic state machine that invokes REAL Phase 1-3 tools and synthesizes grounded Persian answers."""
        # Collect tool responses already received in this turn
        tool_responses: list[dict[str, Any]] = []
        last_user_prompt = ""
        for msg in messages:
            role = msg.get("role")
            content = str(msg.get("content") or "")
            if role == "user" and "<tool_response>" in content:
                for m_tr in re.finditer(r"<tool_response>(.*?)</tool_response>", content, re.DOTALL):
                    inner = m_tr.group(1).strip()
                    try:
                        tool_responses.append(json.loads(inner))
                    except json.JSONDecodeError:
                        tool_responses.append({"raw": inner})
            elif role == "user":
                last_user_prompt = content.strip()

        # Step 1 (no tools executed yet): inspect prompt and choose real read-only tools!
        if not tool_responses:
            # Ambiguous single-word or super-short architectural request -> voluntary ask_user!
            if len(last_user_prompt.split()) <= 4 and any(
                kw in last_user_prompt for kw in ("بهترین دیتابیس", "کدام مدل", "پیشنهاد بده")
            ):
                return AgentStepOutput(
                    content="<think>پرسش بسیار کلی است؛ ابتدا از کاربر با ask_user شفاف‌سازی می‌خواهم.</think>",
                    tool_calls=[
                        AgentToolCall(
                            call_id="call_ask_1",
                            name="ask_user",
                            raw_arguments={
                                "question": "برای ارائه پاسخ دقیق‌تر، محدودیت سخت‌افزاری یا هدف اصلی شما کدام است؟",
                                "options": [
                                    "اجرا روی پردازنده ۳۲ بیتی یا رم محدود (< ۴ گیگابایت)",
                                    "سرور ۶۴ بیتی با مقیاس متوسط و پایداری بالا",
                                    "پژوهش سریع با اولویت دقت معرفتی حداکثری",
                                ],
                            },
                        )
                    ],
                    finish_reason="tool_calls",
                )

            planned: list[AgentToolCall] = [
                AgentToolCall(
                    call_id="call_kb_1",
                    name="kb_query",
                    raw_arguments={"category_slug": "", "query": last_user_prompt[:200], "top_k": 3},
                )
            ]

            url_match = _URL_RE.search(last_user_prompt)
            if url_match:
                planned.append(
                    AgentToolCall(
                        call_id="call_web_read_1",
                        name="read_webpage",
                        raw_arguments={"url": url_match.group(0), "focus_query": last_user_prompt[:200]},
                    )
                )
            elif _MATH_EXPR_RE.search(last_user_prompt):
                expr = self._extract_safe_python_check(last_user_prompt)
                if expr:
                    planned.append(
                        AgentToolCall(
                            call_id="call_bash_1",
                            name="bash",
                            raw_arguments={"command": f"python3 -c {json.dumps(expr)}"},
                        )
                    )

            return AgentStepOutput(
                content=(
                    "<think>\n"
                    "ابتدا مخزن دانش خصوصی (kb_query) را بررسی می‌کنم و در صورت نیاز ابزار راستی‌آزمایی مرتبط را موازی اجرا می‌نمایم.\n"
                    "</think>"
                ),
                tool_calls=planned,
                finish_reason="tool_calls",
            )

        # Step 2 (tool responses received): synthesize grounded Persian reply with <v_quote>!
        kb_cards: list[dict[str, Any]] = []
        bash_outputs: list[str] = []
        web_snippets: list[str] = []
        for tr in tool_responses:
            if isinstance(tr.get("cards"), list):
                kb_cards.extend(tr["cards"])
            if "exit_code" in tr and tr.get("stdout"):
                bash_outputs.append(str(tr["stdout"]).strip())
            if isinstance(tr.get("content"), str) and tr["content"].strip():
                web_snippets.append(tr["content"].strip()[:400])

        is_adv = role_profile == "adversarial_dora"
        header = (
            "### نقد معرفتی (Adversarial-DoRA — حالت نقادی خصمانه)\n"
            if is_adv
            else ""
        )

        sections: list[str] = []
        if kb_cards:
            top = kb_cards[0]
            if top.get("is_valid") and float(top.get("score", 0.0)) > 0.55:
                concl = str(top.get("winning_conclusion", "")).strip()
                sections.append(
                    f"بر اساس کارت تاییدشده در مخزن دانش خصوصی (`{top.get('category_slug')}`، امتیاز `{top.get('score')}`):\n"
                    f"<v_quote>{concl}</v_quote>"
                )
        if bash_outputs:
            out_line = bash_outputs[0]
            sections.append(
                f"نتیجه راستی‌آزمایی مستقیم در سندباکس آفلاین `bash`:\n"
                f"<v_quote>{out_line}</v_quote>"
            )
        if web_snippets:
            clean_snip = re.sub(r"</?untrusted_web_content>", "", web_snippets[0]).strip()
            if clean_snip:
                sections.append(f"چکیده استخراج‌شده از منبع وب:\n<v_quote>{clean_snip[:240]}</v_quote>")

        if not sections:
            if is_adv:
                sections.append(
                    "برای نقد علمی این گزاره، ابتدا باید فرض‌های پنهان، موارد مرزی (Edge Cases) و شواهد عینی آن بررسی شود. "
                    "در حال حاضر هیچ کارت تاییدشده‌ای در مخزن دانش یافت نشد؛ برای کشف قطعی با داور جابه‌جا-میانگین‌گیر، می‌توانید حالت **کشف دوقلو (Binary Discovery)** را اجرا کنید."
                )
            else:
                sections.append(
                    "مخزن دانش خصوصی بررسی شد و کارت تاییدشده مستقیمی برای این پرسش موجود نبود. "
                    "برای جلوگیری از هرگونه ادعای بی‌سند، هیچ عدد یا لینکی جعل نمی‌کنم؛ می‌توانید یک لینک معتبر بدهید، محاسبه دقیق بخواهید، یا حالت **کشف دوقلو (Binary Discovery)** را فعال کنید."
                )

        think_note = (
            "خروجی واقعی ابزارها بررسی شد. بر اساس اصل صداقت معرفتی، فقط شواهد تاییدشده را در پاسخ فارسی گزارش می‌کنم."
            if not is_adv
            else "ادعا را از دیدگاه منتقد معرفتی و با تکیه بر شواهد عینی ابزارها بررسی کردم تا فرض‌های پنهان و مثال‌های نقض مشخص شوند."
        )
        return AgentStepOutput(
            content=f"<think>\n{think_note}\n</think>\n\n{header}" + "\n\n".join(sections),
            tool_calls=[],
            finish_reason="stop",
        )

    @staticmethod
    def _extract_safe_python_check(prompt: str) -> str | None:
        if "0.1" in prompt and "0.2" in prompt and "0.3" in prompt:
            return "print(0.1 + 0.2, (0.1 + 0.2) == 0.3)"
        m = re.search(r"(\d+)\s*!", prompt)
        if m:
            n = min(int(m.group(1)), 50)
            return f"import math; print('{n}! =', math.factorial({n}))"
        m2 = re.search(r"(\d+(?:\.\d+)?)\s*([\+\-\*\/])\s*(\d+(?:\.\d+)?)", prompt)
        if m2:
            a, op, b = m2.group(1), m2.group(2), m2.group(3)
            if op == "/" and float(b) == 0:
                return "print('division_by_zero_undefined')"
            return f"print('{a} {op} {b} =', {a} {op} {b})"
        return None


# ---------------------------------------------------------------------------
# Unified Epistemic Runtime Service (Phases 0-9)
# ---------------------------------------------------------------------------


class EpistemicRuntimeService:
    """Self-contained End-to-End Epistemic Service wired into FastAPI & CLI."""

    def __init__(
        self,
        *,
        data_dir: str | Path,
        router: EpistemicModelRouter | None = None,
        search_gateway: MultiEngineSearchGateway | None = None,
        dry_run_default: bool | None = None,
        hf_vault_repo_id: str | None = None,
        hf_vault_token: str | None = None,
        resolve_dns: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.vault_dir = self.data_dir / "epistemic_vault"
        self.search_cache_path = self.data_dir / "search_cache.sqlite"

        env_dry_run = os.getenv("AAIP_DISCOVERY_DRY_RUN", "true").strip().lower() not in {
            "0",
            "false",
            "no",
            "live",
        }
        self.dry_run_default = env_dry_run if dry_run_default is None else bool(dry_run_default)

        repo_id = hf_vault_repo_id if hf_vault_repo_id is not None else os.getenv("HF_VAULT_REPO_ID", "").strip() or None
        if hf_vault_token:
            os.environ.setdefault("HF_VAULT_TOKEN", hf_vault_token)

        self.vault = DialecticalVault(
            self.vault_dir,
            enable_hf_commit=not self.dry_run_default,
            hf_repo_id=repo_id,
        )
        self.commit_queue = VaultCommitQueue(self.vault)
        self.search_gateway = search_gateway or MultiEngineSearchGateway(
            cache_db_path=self.search_cache_path
        )
        self.read_only_dispatcher = ReadOnlyToolDispatcher(
            vault=self.vault,
            search_gateway=self.search_gateway,
            resolve_dns=resolve_dns,
        )
        self.router = router or EpistemicModelRouter()

    def status_snapshot(self) -> dict[str, Any]:
        """Return live 32-bit/64-bit hardware, vault, backend, and Phase 0 lock telemetry."""
        try:
            locks = verify_phase0_sha256_locks()
            phase0_locks_ok = True
            lock_count = len(locks)
        except Exception as exc:
            phase0_locks_ok = False
            lock_count = 0
            locks = {"error": str(exc)}

        cats = self.vault.kb_list_categories()
        return {
            "ok": True,
            "architecture_bits": struct.calcsize("P") * 8,
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "storage_engine": "sqlite3_fts5_float16",
            "embedder_mode": self.vault.embedder.mode,
            "llm_backend_mode": self.router.backend_mode,
            "core_model": self.router.core_model_name,
            "adversarial_model": self.router.adversarial_model_name,
            "discovery_dry_run_default": self.dry_run_default,
            "phase0_locks_verified": phase0_locks_ok,
            "phase0_lock_count": lock_count,
            "vault_total_cards": cats.get("total_cards", 0),
            "vault_categories_count": len(cats.get("categories", [])),
            "private_hf_vault_configured": bool(self.vault.hf_repo_id),
        }

    async def run_chat_turn(
        self,
        *,
        user_message: str,
        history: list[dict[str, Any]] | None = None,
        mode: str = "default",  # "default" | "disagreement"
        sse_emit: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
        max_steps: int = 15,
    ) -> AgentTurnResult:
        """Execute Phase 4 continuous turn loop in Default Chat or Adversarial-DoRA Disagreement Mode."""
        is_disagreement = mode == "disagreement"
        sys_prompt = (
            ADVERSARIAL_CRITIC_SYSTEM_PROMPT if is_disagreement else EPISTEMIC_CORE_SYSTEM_PROMPT
        )
        role_profile = "adversarial_dora" if is_disagreement else "core"

        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        for item in history or []:
            if item.get("role") in {"user", "assistant"} and item.get("content"):
                messages.append({"role": item["role"], "content": str(item["content"])})
        messages.append({"role": "user", "content": user_message})

        async def _gen(msgs: list[dict[str, Any]]) -> AgentStepOutput:
            return await self.router.generate_step(
                msgs,
                role_profile=role_profile,
                temperature=0.25 if is_disagreement else 0.15,
                include_read_only_tools=True,
            )

        return await run_epistemic_agent_turn(
            messages=messages,
            generate_fn=_gen,
            tool_executor=self.read_only_dispatcher.dispatch,
            sse_emit=sse_emit,
            max_steps=max_steps,
        )

    async def run_discovery(
        self,
        *,
        proposition: str,
        category_slug: str = "general/epistemic_discovery",
        dry_run: bool | None = None,
        max_rounds: int = 3,
        progress_emit: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
    ) -> DiscoveryResult:
        """Execute full Phase 8/9 6-Step Binary Discovery using active router + real tools."""
        clean_slug = _sanitize_category_slug(category_slug)
        effective_dry_run = self.dry_run_default if dry_run is None else bool(dry_run)

        async def _emit(step_name: str, payload: dict[str, Any]) -> None:
            if progress_emit is not None:
                await progress_emit(step_name, payload)

        await _emit(
            "discovery_start",
            {
                "proposition": proposition,
                "category_slug": clean_slug,
                "dry_run": effective_dry_run,
            },
        )

        async def _run_mirror(
            prop: str,
            slug: str,
            rnd: int,
            hist: list[dict[str, Any]],
            *,
            is_antithesis: bool,
        ) -> MirrorTurnOutput:
            role_label = "mirror_2_antithesis" if is_antithesis else "mirror_1_thesis"
            await _emit("discovery_mirror_start", {"round": rnd, "role": role_label})

            # If an external OpenAI/llama-server/vLLM backend is configured, run full Phase 4 read-only loop!
            if self.router.backend_mode == "openai_compat":
                role_sys = (
                    ADVERSARIAL_CRITIC_SYSTEM_PROMPT
                    if is_antithesis
                    else EPISTEMIC_CORE_SYSTEM_PROMPT
                )
                prior = "\n".join(
                    f"[{h['role']} R{h['round']}]: {h['argument'][:500]}" for h in hist[-4:]
                )
                mirror_prompt = (
                    f"گزاره هدف: {prop}\nدسته: {slug}\nدور مناظره: {rnd}\n"
                    + (f"بحث قبلی:\n{prior}\n" if prior else "")
                    + (
                        "وظیفه (Mirror 2 — منتقد خصمانه): مثال نقض، فرض پنهان یا آزمون bash/وب بیاب و شواهد دقیق را در <v_quote>...</v_quote> بیاور. اگر ادعا کاملاً درست بود در پایان بنویس [CONCEDE]."
                        if is_antithesis
                        else "وظیفه (Mirror 1 — دفاع مستند): بهترین صورت‌بندی و شواهد تاییدشده را با ابزارهای خواندنی بیاب و در <v_quote>...</v_quote> نقل‌قول دقیق کن."
                    )
                )
                turn = await self.run_chat_turn(
                    user_message=mirror_prompt,
                    mode="disagreement" if is_antithesis else "default",
                    max_steps=6,
                )
                ev_records: list[ToolEvidenceRecord] = []
                for tr in turn.tool_trace:
                    res = tr.get("result") or {}
                    raw_blob = json.dumps(res, ensure_ascii=False)
                    if isinstance(res.get("stdout"), str) and res["stdout"].strip():
                        raw_blob = res["stdout"]
                    elif isinstance(res.get("content"), str) and res["content"].strip():
                        raw_blob = res["content"]
                    ev_records.append(
                        ToolEvidenceRecord(source=f"tool:{tr.get('tool', 'unknown')}", raw_text=raw_blob)
                    )
                conceded = "[CONCEDE]" in turn.final_answer
                out = MirrorTurnOutput(
                    role=role_label,
                    argument=turn.final_answer.replace("[CONCEDE]", "").strip(),
                    tool_evidence=ev_records,
                    conceded=conceded,
                )
                await _emit("discovery_mirror_done", {"round": rnd, "role": role_label, "conceded": conceded})
                return out

            # Deterministic real-tool execution path (always works offline with real Phase 1 bash!)
            ev_records = []
            expr = EpistemicModelRouter._extract_safe_python_check(prop)
            if expr and is_antithesis:
                bash_res = await asyncio.to_thread(
                    run_safe_bash, f"python3 -c {json.dumps(expr)}", timeout_sec=10.0
                )
                stdout_clean = str(bash_res.get("stdout") or "").strip()
                if bash_res.get("exit_code") == 0 and stdout_clean:
                    ev_records.append(ToolEvidenceRecord(source="bash:sandbox_verify", raw_text=stdout_clean))
                    arg_text = (
                        f"با اجرای مستقیم در سندباکس آفلاین `bash` شواهد عینی به دست آمد: "
                        f"<v_quote>{stdout_clean}</v_quote>. این خروجی دقیق معیار راستی‌آزمایی گزاره است."
                    )
                    out = MirrorTurnOutput(role=role_label, argument=arg_text, tool_evidence=ev_records)
                    await _emit("discovery_mirror_done", {"round": rnd, "role": role_label, "conceded": False})
                    return out

            arg_text = (
                f"بررسی انتقادی (Mirror 2، دور {rnd}) درباره «{prop}»: باید فرض‌های پنهان و موارد مرزی با شواهد عینی تایید شوند."
                if is_antithesis
                else f"صورت‌بندی اولیه (Mirror 1، دور {rnd}) درباره «{prop}»: این گزاره نیازمند آزمون تجربی یا سند مستقیم برای تایید یا رد است."
            )
            out = MirrorTurnOutput(role=role_label, argument=arg_text, tool_evidence=ev_records)
            await _emit("discovery_mirror_done", {"round": rnd, "role": role_label, "conceded": False})
            return out

        async def _arbiter_pass(
            prop: str,
            cand_a: str,
            cand_b: str,
            verified_ev: list[dict[str, str]],
        ) -> dict[str, Any]:
            if self.router.backend_mode == "openai_compat":
                judge_prompt = (
                    "تو داور بی‌طرف معرفتی هستی. خروجی را فقط به صورت JSON با کلیدهای "
                    "`score_a` (0..1), `score_b` (0..1), `confidence` (0..1), `winning_conclusion` (فارسی، >=30 کاراکتر), "
                    "`educational_refutation_map` (لیست `{defeated_argument, why_it_failed}`), "
                    "`volatility_class` (`immutable_logic_or_core_cs`|`slow_moving_science_or_engineering`|`fast_moving_tech_or_policy`|`volatile_news_or_market`) بده.\n\n"
                    f"گزاره: {prop}\nشواهد تاییدشده: {json.dumps(verified_ev, ensure_ascii=False)}\n"
                    f"کاندید A:\n{cand_a[:1200]}\n\nکاندید B:\n{cand_b[:1200]}"
                )
                step = await self.router.generate_step(
                    [{"role": "user", "content": judge_prompt}],
                    role_profile="core",
                    temperature=0.0,
                    max_tokens=700,
                    include_read_only_tools=False,
                )
                raw_txt = strip_think_blocks(step.content)
                m_json = re.search(r"\{.*\}", raw_txt, re.DOTALL)
                if m_json:
                    try:
                        parsed = json.loads(m_json.group(0))
                        if "score_a" in parsed and "score_b" in parsed:
                            return parsed
                    except json.JSONDecodeError:
                        pass

            # Evidence-grounded deterministic scoring: candidate containing verified <v_quote> wins cleanly!
            a_hits = sum(1 for ev in verified_ev if ev["v_quote"] in cand_a)
            b_hits = sum(1 for ev in verified_ev if ev["v_quote"] in cand_b)
            score_a = min(0.96, 0.45 + 0.35 * a_hits)
            score_b = min(0.96, 0.45 + 0.35 * b_hits)
            conf = 0.90 if verified_ev else 0.45
            winner_txt = cand_a if score_a >= score_b else cand_b
            conclusion = (
                f"بر اساس راستی‌آزمایی عینی ({verified_ev[0]['source']}): {winner_txt}"
                if verified_ev
                else f"شواهد تاییدشده کافی برای ثبت قطعی درباره «{prop}» یافت نشد."
            )
            return {
                "score_a": score_a,
                "score_b": score_b,
                "confidence": conf,
                "winning_conclusion": conclusion[:600],
                "educational_refutation_map": (
                    [
                        {
                            "defeated_argument": "ادعای اولیه بدون آزمون تجربی در محیط ایزوله",
                            "why_it_failed": f"خروجی عینی ابزار تایید کرد: {verified_ev[0]['v_quote']}",
                        }
                    ]
                    if verified_ev
                    else []
                ),
                "volatility_class": "immutable_logic_or_core_cs" if verified_ev else "slow_moving_science_or_engineering",
            }

        res = await run_binary_discovery(
            proposition=proposition,
            category_slug=clean_slug,
            vault=self.vault,
            mirror1_fn=lambda p, s, r, h: _run_mirror(p, s, r, h, is_antithesis=False),
            mirror2_fn=lambda p, s, r, h: _run_mirror(p, s, r, h, is_antithesis=True),
            arbiter_pass_fn=_arbiter_pass,
            commit_queue=self.commit_queue,
            dry_run=effective_dry_run,
            max_rounds=max_rounds,
        )
        await _emit("discovery_done", asdict(res))
        return res

    def read_dry_run_log(self, limit: int = 20) -> list[dict[str, Any]]:
        """Read recent Phase 8 dry-run discovery records without polluting cards.sqlite."""
        log_path = self.vault_dir / "dry_run_discoveries.jsonl"
        if not log_path.exists():
            return []
        lines = [ln.strip() for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        entries: list[dict[str, Any]] = []
        for ln in lines[-max(1, int(limit)) :]:
            try:
                entries.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        return list(reversed(entries))

    async def run_phase9_unlock_diagnostics(self) -> dict[str, Any]:
        """Run non-destructive Phase 9 Unlock Gate verification in an isolated temp vault."""
        import tempfile

        locks = verify_phase0_sha256_locks()
        with tempfile.TemporaryDirectory(prefix="aaip_p9_gate_") as tmp:
            temp_svc = EpistemicRuntimeService(
                data_dir=Path(tmp),
                router=EpistemicModelRouter(llm_base_url=""),  # deterministic bash-verified check
                dry_run_default=False,
                resolve_dns=False,
            )
            try:
                # Test A: False premise IEEE-754 bash verification -> live commit -> short-circuit hit
                prop_a = "آیا 0.1 + 0.2 == 0.3 در پایتون برای float دقیق است؟"
                r1 = await temp_svc.run_discovery(
                    proposition=prop_a,
                    category_slug="programming/numerics",
                    dry_run=False,
                    max_rounds=2,
                )
                r2 = await temp_svc.run_discovery(
                    proposition=prop_a,
                    category_slug="programming/numerics",
                    dry_run=False,
                    max_rounds=2,
                )
                test_a_ok = (
                    r1.status == "committed_live"
                    and r1.commit_result.get("committed") is True
                    and r2.status == "short_circuit_cache_hit"
                    and r2.cache_hit is True
                    and r2.rounds_executed == 0
                )

                # Test B: Fabricated <v_quote> firewall
                ver, rej = verify_v_quotes(
                    arguments=["<v_quote>FABRICATED HALLUCINATION QUOTE</v_quote>"],
                    transcripts=[ToolEvidenceRecord(source="bash", raw_text="real stdout only")],
                )
                test_b_ok = len(ver) == 0 and len(rej) == 1

                return {
                    "ok": bool(test_a_ok and test_b_ok and len(locks) >= 2),
                    "phase0_sha256_locks_ok": len(locks) >= 2,
                    "test_a_false_premise_and_short_circuit_ok": test_a_ok,
                    "test_b_v_quote_firewall_ok": test_b_ok,
                    "short_circuit_score": (r2.cached_card or {}).get("score"),
                }
            finally:
                await temp_svc.commit_queue.stop()
