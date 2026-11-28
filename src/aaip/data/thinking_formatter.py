"""Deep-thinking (<think>...</think>) protocol and system prompt policy for AAIP.

Key design invariants (verified against counterexamples):
1. Never double-wrap <think><think> when assistant text already contains a valid
   thinking block.
2. Reject malformed/unclosed <think> tags, orphan </think>, empty thinking blocks,
   or empty final answers after </think>.
3. Ignore literal `<think>` mentions inside code blocks when validating tags.
4. Preserve task/persona-specific system prompts so assistant replies never
   contradict their system instructions; only replace generic assistant prompts
   or inject the canonical AAIP prompt when none is present.
"""

from __future__ import annotations

import re
from typing import Final

AAIP_SYSTEM_DIRECT_FA: Final[str] = (
    "تو دستیار هوشمند فارسی‌زبان AAIP هستی. به زبان فارسی روان، دقیق، شفاف و طبیعی پاسخ بده "
    "و در گفتگوهای چندنوبتی پیوستگی بحث را حفظ کن."
)

AAIP_SYSTEM_THINKING_FA: Final[str] = (
    "تو دستیار هوشمند فارسی‌زبان AAIP هستی. پیش از ارائه پاسخ نهایی، مسئله را گام‌به‌گام و "
    "دقیق در بلوک <think>...</think> تحلیل کن، فرضیات و مثال‌های نقض احتمالی را بسنج و سپس "
    "پاسخ نهایی را به زبان فارسی روان، شفاف و مستند بنویس."
)

AAIP_SYSTEM_DIRECT_EN: Final[str] = (
    "You are AAIP, a helpful, accurate, and clear AI assistant. Maintain multi-turn conversation "
    "coherence and answer directly and concisely."
)

AAIP_SYSTEM_THINKING_EN: Final[str] = (
    "You are AAIP, a helpful and rigorous AI assistant. Think step by step inside "
    "<think>...</think> before giving your final clear and accurate answer."
)

_THINK_TAG_RE: Final[re.Pattern[str]] = re.compile(r"</?think>")

# Boilerplate system prompts that are unsafe or conflict with AAIP identity.
_BLOCKED_SYSTEM_RE: Final[re.Pattern[str]] = re.compile(
    r"(بدون\s+سانسور|uncensored|ignore\s+all\s+safety|jailbreak)",
    re.IGNORECASE,
)

# Generic assistant system prompts safe to replace with canonical AAIP prompt.
_GENERIC_SYSTEM_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"^شما یک دستیار( هوش مصنوعی)?( مفید| کمک[‌\s]?کننده| فارسی[‌\s]?زبان)? هستید[.\s]*$"),
    re.compile(r"^تو یک دستیار( هوش مصنوعی)?( مفید| کمک[‌\s]?کننده)? هستی[.\s]*$"),
    re.compile(r"^you are a helpful( ai)? assistant\.?$", re.IGNORECASE),
    re.compile(r"^you are qwen.*$", re.IGNORECASE),
)


def _strip_code_preserving_length(text: str) -> str:
    """Replace fenced/inline code blocks with spaces of equal length so indices align."""
    from aaip.data.persian_cleaner import _CODE_SEGMENT_RE

    return _CODE_SEGMENT_RE.sub(lambda m: " " * len(m.group(0)), text)


def validate_think_tags(text: str) -> tuple[bool, bool, str]:
    """Validate <think>...</think> protocol in an assistant message.

    Uses index-preserving code masking so literal `<think>`/`</think>` inside
    code blocks never interfere with protocol tag boundaries.

    Returns:
        (is_valid, has_think_block, reason)
    """
    masked = _strip_code_preserving_length(text)
    matches = list(_THINK_TAG_RE.finditer(masked))
    if not matches:
        return True, False, "no_think_block"

    tags = [m.group(0) for m in matches]
    # Must be exactly one opening <think> followed by one closing </think>
    if tags != ["<think>", "</think>"]:
        return False, False, f"malformed_think_tags:{tags}"

    open_m, close_m = matches[0], matches[1]
    # Verify protocol block sits at the beginning (only whitespace before <think>)
    if text[: open_m.start()].strip():
        return False, False, "think_block_not_at_start"

    think_body = text[open_m.end() : close_m.start()].strip()
    final_answer = text[close_m.end() :].strip()
    if not think_body:
        return False, False, "empty_think_body"
    if not final_answer:
        return False, False, "empty_final_answer_after_think"

    return True, True, "valid_think_block"


def attach_reasoning(
    assistant_text: str,
    reasoning: str | None = None,
) -> tuple[str | None, bool, str]:
    """Ensure consistent <think>...</think> formatting without double-wrapping.

    Returns:
        (formatted_text_or_None, has_thinking, status_reason)
    """
    cleaned_reply = (assistant_text or "").strip()
    if not cleaned_reply:
        return None, False, "empty_assistant_reply"

    is_valid, already_has_think, reason = validate_think_tags(cleaned_reply)
    if not is_valid:
        return None, False, reason

    if already_has_think:
        # Never double-wrap even if a separate `reasoning` column is also populated.
        return cleaned_reply, True, "preserved_existing_think"

    cleaned_reasoning = (reasoning or "").strip()
    if cleaned_reasoning:
        # Guard against stray <think> tags inside the reasoning field itself.
        cleaned_reasoning = re.sub(r"</?think>", "", cleaned_reasoning).strip()
        if cleaned_reasoning:
            wrapped = f"<think>\n{cleaned_reasoning}\n</think>\n\n{cleaned_reply}"
            ok, has_think, check_reason = validate_think_tags(wrapped)
            if not ok:
                return None, False, check_reason
            return wrapped, has_think, "wrapped_reasoning_column"

    return cleaned_reply, False, "direct_reply"


def _is_generic_system_prompt(text: str) -> bool:
    normalized = " ".join(text.strip().split())
    return any(p.match(normalized) for p in _GENERIC_SYSTEM_PATTERNS)


def get_canonical_system_prompt(language: str, has_thinking: bool) -> str:
    """Select the canonical AAIP system prompt for language & thinking mode."""
    if language == "en":
        return AAIP_SYSTEM_THINKING_EN if has_thinking else AAIP_SYSTEM_DIRECT_EN
    return AAIP_SYSTEM_THINKING_FA if has_thinking else AAIP_SYSTEM_DIRECT_FA


def apply_system_prompt_policy(
    messages: list[dict[str, str]],
    *,
    language: str = "fa",
    has_thinking: bool = False,
    drop_uncensored: bool = True,
) -> tuple[list[dict[str, str]] | None, str]:
    """Apply safe system prompt normalization without breaking persona-specific tasks.

    Returns:
        (updated_messages_or_None, policy_action)
    """
    if not messages:
        return None, "empty_messages"

    canonical = get_canonical_system_prompt(language=language, has_thinking=has_thinking)
    first = messages[0]

    if first.get("role") != "system":
        return [{"role": "system", "content": canonical}, *messages], "injected_canonical"

    sys_content = (first.get("content") or "").strip()
    if not sys_content:
        return [{"role": "system", "content": canonical}, *messages[1:]], "replaced_empty_system"

    if drop_uncensored and _BLOCKED_SYSTEM_RE.search(sys_content):
        return None, "dropped_blocked_system_prompt"

    if _is_generic_system_prompt(sys_content):
        return [{"role": "system", "content": canonical}, *messages[1:]], "replaced_generic_system"

    # Task/persona-specific system prompt: preserve it so assistant output remains consistent!
    return messages, "preserved_specific_system"
