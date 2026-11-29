"""Continuous Multi-Turn Persian Deep-Thinking Chat Engine for AAIP.

Key architectural guarantees:
1. Official Qwen multi-turn rule: historical assistant turns NEVER reinject `<think>`
   traces into the outbound prompt (up to ~70% token savings + no thought loops).
2. Rolling context window manager: keeps recent turns verbatim and compresses older
   turns into a concise Persian rolling summary when estimated tokens exceed 70% of
   `max_context_tokens`.
3. Dual-mode decoding profiles:
   - Deep-thinking mode: non-greedy sampling (`temperature=0.6, top_p=0.95, top_k=20`,
     avoiding Qwen's documented greedy-repetition degradation) + optional `<think>\\n`
     generation prefill when forced.
   - Direct mode: concise Persian sampling (`temperature=0.5, top_p=0.85, top_k=20`).
4. Supports inline mode directives (`/think`, `/no_think`, `/فکر`, `/مستقیم`) per turn.
5. Graceful `<think>` output parser: cleanly handles valid `<think>...</think>`,
   prefilled `<think>\\n`, AND truncated outputs where `max_new_tokens` stopped before
   `</think>` (never crashes or returns empty blank text).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from aaip.data.persian_cleaner import normalize_persian_text
from aaip.data.thinking_formatter import (
    AAIP_SYSTEM_DIRECT_FA,
    AAIP_SYSTEM_THINKING_FA,
    _THINK_TAG_RE,
    _strip_code_preserving_length,
)
from aaip.inference.session_store import ChatSession, SessionStore

# Inline user directives for dynamic per-turn thinking toggle
_FORCE_THINK_DIRECTIVE_RE = re.compile(r"(?:^|\s)(/think|/فکر)(?=\s|$)", re.IGNORECASE)
_FORCE_DIRECT_DIRECTIVE_RE = re.compile(
    r"(?:^|\s)(/no_think|/nothink|/مستقیم|/سریع)(?=\s|$)", re.IGNORECASE
)

# Simple greetings / short conversational acknowledgements that do NOT need deep thinking
_GREETING_TOKEN = (
    r"(?:سلام|درود|خوبی|خوبین|خوبید|حالت\s*چطوره|حالتون\s*چطوره|چطوری|چطورین|چه\s*خبر|"
    r"ممنون|مرسی|متشکرم|خداحافظ|بای|صبح\s*بخیر|شب\s*بخیر|عصر\s*بخیر|"
    r"hi|hello|hey|how\s+are\s+you|thanks|thank\s+you|ok|okay|باشه|چشم)"
)
_SIMPLE_GREETING_RE = re.compile(
    rf"^\s*{_GREETING_TOKEN}(?:[!؟?.,،\s]+{_GREETING_TOKEN})*[!؟?.,،\s]*$",
    re.IGNORECASE,
)

# Analytical, reasoning, math, comparison, and counterexample cues in Persian & English
# Note: exclude conversational "چطوره/چطوری/چطورین" (how are you) via negative lookahead.
_ANALYTICAL_CUE_RE = re.compile(
    r"(چرا|چگونه|چطور(?!ه|ی|ین|ید)|تحلیل|مقایسه|مثال\s*نقض|اثبات|محاسبه|معادله|درصد|احتمال|منطق|"
    r"مزایا|معایب|استدلال|گام[‌\s]?به[‌\s]?گام|فکر\s*کن|بررسی\s*کن|کدام\s*بهتر|"
    r"why|how(?!\s+are\s+you)|compare|prove|calculate|counterexample|analyze|step by step)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SamplingProfile:
    """Decoding parameters following Qwen thinking vs non-thinking guidelines."""

    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    max_new_tokens: int
    do_sample: bool = True


DEFAULT_THINKING_SAMPLING = SamplingProfile(
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    repetition_penalty=1.08,
    max_new_tokens=768,
    do_sample=True,
)

DEFAULT_DIRECT_SAMPLING = SamplingProfile(
    temperature=0.5,
    top_p=0.85,
    top_k=20,
    repetition_penalty=1.08,
    max_new_tokens=384,
    do_sample=True,
)


@dataclass
class ChatEngineConfig:
    """Configuration for continuous multi-turn Persian deep-thinking chat."""

    max_context_tokens: int = 4096
    summary_trigger_ratio: float = 0.70
    recent_turns_to_keep: int = 4
    prefill_think_tag: bool = True
    thinking_sampling: SamplingProfile = DEFAULT_THINKING_SAMPLING
    direct_sampling: SamplingProfile = DEFAULT_DIRECT_SAMPLING
    system_prompt_direct_fa: str = AAIP_SYSTEM_DIRECT_FA
    system_prompt_thinking_fa: str = AAIP_SYSTEM_THINKING_FA
    chars_per_token_fa: float = 2.2


@dataclass
class ChatResponse:
    """Structured turn response returned to CLI / API / UI callers."""

    session_id: str
    turn_id: int
    answer: str
    thinking: str | None
    thinking_mode_used: bool
    thinking_truncated: bool
    estimated_prompt_tokens: int
    context_was_summarized: bool


class GenerationBackend(Protocol):
    """Protocol implemented by HF local models, GGUF runners, or test mocks."""

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        sampling: SamplingProfile,
        prefill_prefix: str = "",
    ) -> str: ...


def parse_mode_directive(user_text: str, default_mode: str = "auto") -> tuple[str, str]:
    """Extract inline `/think` or `/no_think` (and Persian equivalents) from user input.

    Preserves newlines and code indentation (counterexample: multi-line Python snippets
    pasted by the user must never be collapsed onto a single line).

    Returns:
        (cleaned_user_text, resolved_mode) where resolved_mode in {"auto", "think", "direct"}.
    """
    text = user_text or ""
    has_think = bool(_FORCE_THINK_DIRECTIVE_RE.search(text))
    has_direct = bool(_FORCE_DIRECT_DIRECTIVE_RE.search(text))

    # If user explicitly wrote both, honor whichever appears LAST in the prompt
    if has_think and has_direct:
        last_think = list(_FORCE_THINK_DIRECTIVE_RE.finditer(text))[-1].start()
        last_direct = list(_FORCE_DIRECT_DIRECTIVE_RE.finditer(text))[-1].start()
        mode = "think" if last_think > last_direct else "direct"
    elif has_think:
        mode = "think"
    elif has_direct:
        mode = "direct"
    else:
        mode = default_mode if default_mode in {"auto", "think", "direct"} else "auto"
        return text.strip(), mode

    # Strip directive tokens without collapsing newlines or code indentation
    cleaned = _FORCE_THINK_DIRECTIVE_RE.sub("", text)
    cleaned = _FORCE_DIRECT_DIRECTIVE_RE.sub("", cleaned)
    cleaned_lines = [line.rstrip() for line in cleaned.splitlines()]
    # Remove leading/trailing empty lines left behind by standalone directive lines
    while cleaned_lines and not cleaned_lines[0].strip():
        cleaned_lines.pop(0)
    while cleaned_lines and not cleaned_lines[-1].strip():
        cleaned_lines.pop()
    return "\n".join(cleaned_lines).strip("\n "), mode


def should_deep_think(user_text: str, mode: str = "auto") -> bool:
    """Decide whether deep-thinking `<think>` mode should activate for this turn."""
    if mode == "think":
        return True
    if mode == "direct":
        return False

    cleaned = (user_text or "").strip()
    if not cleaned or _SIMPLE_GREETING_RE.match(cleaned):
        return False
    if _ANALYTICAL_CUE_RE.search(cleaned):
        return True
    # Multi-clause or numerical problem prompts benefit from step-by-step thinking
    if len(cleaned) >= 120:
        return True
    if len(re.findall(r"[0-9۰-۹]+", cleaned)) >= 2:
        return True
    return False


def parse_model_output(
    raw_output: str,
    *,
    prefilled_think: bool = False,
) -> tuple[str | None, str, bool]:
    """Parse raw model text into `(thinking, answer, thinking_truncated)`.

    Counterexample-safe guarantees:
    1. Handles prefilled `<think>\\n` (where model starts generating directly inside thinking).
    2. Handles literal `` `<think>` `` / `` `</think>` `` inside code blocks via index-preserving masking.
    3. Handles truncated outputs where generation hit `max_new_tokens` before emitting `</think>`
       by returning the partial reasoning gracefully without losing text or crashing.
    """
    text = (raw_output or "").strip()
    if prefilled_think and not text.startswith("<think>"):
        text = f"<think>\n{text}"

    if not text:
        return None, "", False

    masked = _strip_code_preserving_length(text)
    matches = list(_THINK_TAG_RE.finditer(masked))
    if not matches:
        return None, text, False

    first = matches[0]
    if first.group(0) == "<think>":
        # Find matching first `</think>` outside code
        close_m = next((m for m in matches[1:] if m.group(0) == "</think>"), None)
        if close_m is not None:
            thinking = text[first.end() : close_m.start()].strip()
            answer = text[close_m.end() :].strip()
            if not answer:
                # Model closed </think> right at the token limit before writing final answer
                fallback_answer = (
                    "تحلیل اولیه انجام شد اما پاسخ نهایی به دلیل محدودیت طول خروجی ناتمام ماند. "
                    "لطفاً «ادامه بده» را ارسال کنید."
                )
                return thinking or None, fallback_answer, True
            return thinking or None, answer, False

        # Unclosed `<think>` due to max_new_tokens cutoff
        partial_think = text[first.end() :].strip()
        fallback_answer = (
            "فرآیند تفکر عمیق به سقف طول خروجی رسید و ناتمام ماند. "
            "می‌توانید با افزایش طول پاسخ یا ارسال «خلاصه پاسخ نهایی را بگو» ادامه دهید."
        )
        return partial_think or None, fallback_answer, True

    # Stray closing `</think>` without opening tag (rare edge case)
    after_close = text[first.end() :].strip()
    before_close = text[: first.start()].strip()
    if after_close:
        return before_close or None, after_close, False
    return None, before_close, False


def _default_extractive_persian_summarizer(
    existing_summary: str,
    turns_to_compress: list[dict[str, str]],
    max_summary_chars: int = 900,
) -> str:
    """Fast, deterministic Persian rolling summary when no separate LLM summarizer is configured."""
    bullets: list[str] = []
    if existing_summary.strip():
        bullets.append(existing_summary.strip())
    for idx in range(0, len(turns_to_compress), 2):
        u_msg = turns_to_compress[idx].get("content", "").strip()
        a_msg = (
            turns_to_compress[idx + 1].get("content", "").strip()
            if idx + 1 < len(turns_to_compress)
            else ""
        )
        u_short = " ".join(u_msg.split())[:140]
        a_short = " ".join(a_msg.split())[:180]
        bullets.append(f"- کاربر: {u_short} | پاسخ: {a_short}")

    merged = "\n".join(bullets)
    if len(merged) > max_summary_chars:
        # Keep the most recent compressed memory tail
        merged = "…\n" + merged[-(max_summary_chars - 2) :]
    return merged.strip()


class ContextWindowManager:
    """Builds clean, bounded multi-turn message payloads without historical `<think>` bloat."""

    def __init__(
        self,
        config: ChatEngineConfig,
        *,
        token_counter: Callable[[list[dict[str, str]]], int] | None = None,
        summarizer: Callable[[str, list[dict[str, str]]], str] | None = None,
    ) -> None:
        self.cfg = config
        self._token_counter = token_counter
        self._summarizer = summarizer or _default_extractive_persian_summarizer

    def estimate_tokens(self, messages: list[dict[str, str]]) -> int:
        if self._token_counter is not None:
            return int(self._token_counter(messages))
        total_chars = sum(len(m.get("content", "")) + 18 for m in messages)
        return int(math.ceil(total_chars / max(self.cfg.chars_per_token_fa, 0.5))) + 16

    def build_messages(
        self,
        session: ChatSession,
        current_user_text: str,
        *,
        deep_think: bool,
    ) -> tuple[list[dict[str, str]], int, bool]:
        """Build outbound prompt messages, applying rolling summary if >70% context budget."""
        base_system = (
            self.cfg.system_prompt_thinking_fa if deep_think else self.cfg.system_prompt_direct_fa
        )

        def _assemble(summary_text: str, start_turn_idx: int) -> list[dict[str, str]]:
            sys_content = base_system
            if summary_text.strip():
                sys_content = (
                    f"{base_system}\n\n"
                    f"خلاصه نوبت‌های قبلی این گفتگو (برای حفظ پیوستگی بحث):\n{summary_text.strip()}"
                )
            msgs: list[dict[str, str]] = [{"role": "system", "content": sys_content}]
            for turn in session.turns[start_turn_idx:]:
                # Official Qwen rule: ONLY clean `assistant_answer` goes into history — NEVER `<think>`!
                msgs.append({"role": "user", "content": turn.user_text})
                msgs.append({"role": "assistant", "content": turn.assistant_answer})
            msgs.append({"role": "user", "content": current_user_text})
            return msgs

        start_idx = min(session.summarized_up_to_turn, len(session.turns))
        messages = _assemble(session.memory_summary, start_idx)
        tok_count = self.estimate_tokens(messages)
        trigger_limit = int(self.cfg.max_context_tokens * self.cfg.summary_trigger_ratio)
        was_summarized = False

        # Compress older unsummarized turns while preserving the latest `recent_turns_to_keep` turns
        keep_recent = max(1, self.cfg.recent_turns_to_keep)
        # Bound summary budget dynamically (~25% of context window) so summary itself never overflows
        max_summary_chars = max(
            120,
            int(self.cfg.max_context_tokens * 0.25 * self.cfg.chars_per_token_fa),
        )

        if tok_count > trigger_limit and (len(session.turns) - start_idx) > keep_recent:
            new_start_idx = len(session.turns) - keep_recent
            turns_to_compress: list[dict[str, str]] = []
            for turn in session.turns[start_idx:new_start_idx]:
                turns_to_compress.append({"role": "user", "content": turn.user_text})
                turns_to_compress.append({"role": "assistant", "content": turn.assistant_answer})

            raw_summary = self._summarizer(session.memory_summary, turns_to_compress)
            if len(raw_summary) > max_summary_chars:
                raw_summary = "…\n" + raw_summary[-(max_summary_chars - 2) :]
            session.memory_summary = raw_summary.strip()
            session.summarized_up_to_turn = new_start_idx
            messages = _assemble(session.memory_summary, new_start_idx)
            tok_count = self.estimate_tokens(messages)
            was_summarized = True

        # Hard safety guard if even recent turns exceed max_context_tokens
        while tok_count > self.cfg.max_context_tokens and len(messages) > 3:
            # Drop the oldest remaining user+assistant pair right after system message
            del messages[1:3]
            tok_count = self.estimate_tokens(messages)

        # Final guard: if summary + current turn still exceeds tight max_context_tokens, trim summary
        if tok_count > self.cfg.max_context_tokens and session.memory_summary:
            excess_tokens = tok_count - self.cfg.max_context_tokens
            excess_chars = int(math.ceil(excess_tokens * self.cfg.chars_per_token_fa)) + 24
            if excess_chars >= len(session.memory_summary):
                session.memory_summary = ""
            else:
                session.memory_summary = "…" + session.memory_summary[excess_chars:]
            messages = _assemble(session.memory_summary, session.summarized_up_to_turn)
            while self.estimate_tokens(messages) > self.cfg.max_context_tokens and len(messages) > 3:
                del messages[1:3]
            tok_count = self.estimate_tokens(messages)

        return messages, tok_count, was_summarized


class HuggingFaceGenerationBackend:
    """Real Transformers inference backend for AAIP merged bf16/fp16 or base+LoRA models."""

    def __init__(
        self,
        model_path_or_id: str,
        *,
        adapter_path: str | None = None,
        device: str | None = None,
    ) -> None:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from aaip.training.loss_masking import ensure_qwen_pad_token
        from aaip.training.precision import resolve_precision_plan

        plan = resolve_precision_plan("auto")
        self.device = device or plan.device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path_or_id, use_fast=True)
        ensure_qwen_pad_token(self.tokenizer)
        self.tokenizer.padding_side = "left"

        eval_dtype = (
            torch.bfloat16
            if (self.device != "cpu" and plan.has_native_bf16)
            else (torch.float16 if self.device != "cpu" else torch.float32)
        )
        tf_major = int(transformers.__version__.split(".", 1)[0])
        dtype_kwarg = "dtype" if tf_major >= 5 else "torch_dtype"
        model = AutoModelForCausalLM.from_pretrained(
            model_path_or_id,
            **{dtype_kwarg: eval_dtype, "low_cpu_mem_usage": True},
        )
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)

        self.model = model.to(self.device).eval()

    def count_tokens(self, messages: list[dict[str, str]]) -> int:
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        sampling: SamplingProfile,
        prefill_prefix: str = "",
    ) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if prefill_prefix:
            prompt = f"{prompt}{prefill_prefix}"

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": sampling.max_new_tokens,
            "repetition_penalty": sampling.repetition_penalty,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": sampling.do_sample,
        }
        if sampling.do_sample:
            gen_kwargs["temperature"] = sampling.temperature
            gen_kwargs["top_p"] = sampling.top_p
            gen_kwargs["top_k"] = sampling.top_k

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        generated = output_ids[0][prompt_len:]
        return self.tokenizer.decode(generated, skip_special_tokens=True)


class AAIPChatEngine:
    """High-level orchestrator for continuous Persian deep-thinking conversations."""

    def __init__(
        self,
        backend: GenerationBackend,
        *,
        config: ChatEngineConfig | None = None,
        store: SessionStore | None = None,
        token_counter: Callable[[list[dict[str, str]]], int] | None = None,
    ) -> None:
        self.backend = backend
        self.cfg = config or ChatEngineConfig()
        self.store = store
        self.context_mgr = ContextWindowManager(self.cfg, token_counter=token_counter)

    def reply(
        self,
        session: ChatSession,
        user_input: str,
        *,
        mode_override: str | None = None,
    ) -> ChatResponse:
        normalized_raw = normalize_persian_text(user_input)
        cleaned_input, resolved_mode = parse_mode_directive(
            normalized_raw,
            default_mode=mode_override or session.default_mode,
        )
        if not cleaned_input:
            raise ValueError("User message cannot be empty after stripping mode directives.")

        deep_think = should_deep_think(cleaned_input, mode=resolved_mode)
        messages, est_tokens, was_summarized = self.context_mgr.build_messages(
            session,
            cleaned_input,
            deep_think=deep_think,
        )

        sampling = self.cfg.thinking_sampling if deep_think else self.cfg.direct_sampling
        # Only prefill `<think>\n` when user explicitly forces `think` mode and prefill is enabled
        use_prefill = bool(deep_think and resolved_mode == "think" and self.cfg.prefill_think_tag)
        prefill_prefix = "<think>\n" if use_prefill else ""

        raw_output = self.backend.generate(
            messages,
            sampling=sampling,
            prefill_prefix=prefill_prefix,
        )
        thinking, answer, truncated = parse_model_output(
            raw_output,
            prefilled_think=use_prefill,
        )

        # Normalize Persian prose in outputs while preserving code blocks untouched
        clean_answer = normalize_persian_text(answer)
        clean_thinking = normalize_persian_text(thinking) if thinking else None

        turn = session.add_turn(
            user_text=cleaned_input,
            assistant_answer=clean_answer,
            assistant_thinking=clean_thinking,
            thinking_mode_used=deep_think,
            thinking_truncated=truncated,
            metadata={
                "resolved_mode": resolved_mode,
                "estimated_prompt_tokens": est_tokens,
                "context_was_summarized": was_summarized,
            },
        )
        if self.store is not None:
            self.store.save(session)

        return ChatResponse(
            session_id=session.session_id,
            turn_id=turn.turn_id,
            answer=clean_answer,
            thinking=clean_thinking,
            thinking_mode_used=deep_think,
            thinking_truncated=truncated,
            estimated_prompt_tokens=est_tokens,
            context_was_summarized=was_summarized,
        )
