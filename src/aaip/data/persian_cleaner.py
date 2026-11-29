"""Persian text normalization and quality filtering with code-block protection.

Key design invariants (verified against counterexamples):
1. Fenced code blocks (```...```) and inline code (`...`) are NEVER modified
   during Persian character normalization so code syntax and string literals
   remain intact.
2. Unexpected CJK characters in an assistant reply are only flagged when the
   user prompt neither contains CJK nor asks about Chinese/Japanese.
3. Repetition-loop detection targets genuine degenerate loops without false
   positives on valid bulleted lists or code snippets.
"""

from __future__ import annotations

import re
from typing import Final

# Split line-anchored Markdown fenced code blocks (```...```) or inline code (`...`)
# while keeping delimiters as captured odd-index segments.
# Line-anchoring fenced blocks prevents stray prose mentions like "داخل بلوک ```python"
# from swallowing subsequent text or `</think>` tags across paragraphs.
_CODE_SEGMENT_RE: Final[re.Pattern[str]] = re.compile(
    r"((?:^[ \t]*```[^\n]*\n[\s\S]*?^[ \t]*```[ \t]*$)|`[^`\n]+`)",
    re.MULTILINE,
)

# Control/invisible noise characters to strip outside code blocks.
# Note: U+200C (ZWNJ / نیم‌فاصله) is intentionally PRESERVED.
_INVISIBLE_NOISE_RE: Final[re.Pattern[str]] = re.compile(r"[\ufeff\u200b\u200e\u200f\u202a-\u202e]")
_REPEATED_ZWNJ_RE: Final[re.Pattern[str]] = re.compile(r"\u200c{2,}")
_EXCESS_NEWLINES_RE: Final[re.Pattern[str]] = re.compile(r"\n{3,}")
_TRAILING_SPACES_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]+\n")

# Character translation table for safe Persian normalization outside code blocks.
_PERSIAN_CHAR_MAP: Final[dict[int, str]] = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic Yeh (ي) -> Persian Yeh (ی)
        "\u0643": "\u06a9",  # Arabic Kaf (ك) -> Persian Kaf (ک)
    }
)

# Known low-quality machine-translation artifacts and dataset provenance leaks.
_ARTIFACT_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"لیست\s+گلوله[\u200c\s]?ای"),
    re.compile(r"__MISSING_SOURCE_SUBSET__"),
    re.compile(r"__UNKNOWN_PROVENANCE__"),
    re.compile(r"\bBEGININPUT\s+BEGINCONTEXT\b"),
)

# CJK Unified Ideographs + Hiragana + Katakana.
_CJK_RE: Final[re.Pattern[str]] = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_CJK_TOPIC_RE: Final[re.Pattern[str]] = re.compile(
    r"(چینی|ژاپنی|کانجی|هیراگانا|کاتاکانا|ماندارین|chinese|japanese|kanji|mandarin|hiragana|katakana)",
    re.IGNORECASE,
)

# Consecutive repetition of a 12+ char phrase at least 5 times (e.g. "سیستم سیستم ...").
_CONSECUTIVE_REPEAT_RE: Final[re.Pattern[str]] = re.compile(r"(.{12,120}?)\1{4,}", re.DOTALL)
# Consecutive repetition of a single word token (3+ chars) 8+ times in a row.
_WORD_SPAM_RE: Final[re.Pattern[str]] = re.compile(r"(\b\w{3,}\b)(?:[\s،,.-]+\1){7,}", re.UNICODE)


def strip_code_segments(text: str) -> str:
    """Return text with fenced and inline code blocks removed (for prose checks)."""
    return _CODE_SEGMENT_RE.sub(" ", text)


def _normalize_prose_segment(segment: str) -> str:
    """Normalize a non-code prose segment safely."""
    s = segment.replace("\r\n", "\n").replace("\r", "\n")
    s = _INVISIBLE_NOISE_RE.sub("", s)
    s = s.translate(_PERSIAN_CHAR_MAP)
    s = _REPEATED_ZWNJ_RE.sub("\u200c", s)
    # Remove stray ZWNJ directly at the start or end of a line
    s = re.sub(r"(^|\n)\u200c+", r"\1", s)
    s = re.sub(r"\u200c+($|\n)", r"\1", s)
    s = _TRAILING_SPACES_RE.sub("\n", s)
    s = _EXCESS_NEWLINES_RE.sub("\n\n", s)
    return s


def normalize_persian_text(text: str) -> str:
    """Normalize Persian prose while keeping fenced/inline code blocks 100% untouched."""
    if not text:
        return ""
    parts = _CODE_SEGMENT_RE.split(text)
    normalized_parts: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            # Odd indices are captured code segments; preserve byte-for-byte
            # except standardizing CRLF line endings.
            normalized_parts.append(part.replace("\r\n", "\n").replace("\r", "\n"))
        else:
            normalized_parts.append(_normalize_prose_segment(part))
    return "".join(normalized_parts).strip()


def contains_translation_artifact(text: str) -> bool:
    """Return True if text contains known machine-translation or dataset corruption artifacts."""
    prose = strip_code_segments(text)
    return any(pattern.search(prose) for pattern in _ARTIFACT_PATTERNS)


def has_repetition_loop(text: str) -> bool:
    """Detect degenerate consecutive repetition loops outside code blocks."""
    prose = strip_code_segments(text).strip()
    if len(prose) < 60:
        return False
    if _CONSECUTIVE_REPEAT_RE.search(prose):
        return True
    if _WORD_SPAM_RE.search(prose):
        return True
    return False


def has_unexpected_cjk(user_text: str, assistant_text: str, max_cjk_chars: int = 4) -> bool:
    """Detect unintended CJK leakage in assistant output.

    Does NOT flag if the user prompt itself contains CJK or asks about Chinese/Japanese.
    """
    if _CJK_RE.search(user_text) or _CJK_TOPIC_RE.search(user_text):
        return False
    prose_reply = strip_code_segments(assistant_text)
    cjk_matches = _CJK_RE.findall(prose_reply)
    return len(cjk_matches) > max_cjk_chars
