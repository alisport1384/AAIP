"""Persian Deep-Thinking Data Booster, Language-Purity Gate, and History Sanitizer.

Addresses three empirical multilingual reasoning bugs identified in Cycle 4 web search:
1. Language-mixing in <think> (arXiv:2505.05408, arXiv:2508.14828, nassimjp/Farsi-Reasoning-SFT):
   If a Persian dataset has only ~6% Persian <think> rows while English replay has ~37%
   English <think> rows, Qwen2.5 shifts to thinking in English for Persian prompts.
   Solution: Enforce a Persian-script ratio gate inside Persian <think> blocks (rejecting
   English-thinking traces masquerading as Persian) and boost Persian <think> ratio to
   a balanced target (default ~28%) while capping English replay <think> share.
2. Train/Inference multi-turn mismatch (Alibaba Qwen Docs 2026, Qwen3/QwQ Guidelines,
   OpenWebUI #32466):
   At inference time, historical assistant turns omit <think>...</think> to save ~70%
   tokens and prevent thought-imitation loops. Therefore, `strip_historical_think_blocks`
   strips <think>...</think> from non-final assistant turns in multi-turn conversations
   so training matches inference 100%.
3. Curated gold-seed integration:
   Loads `data/seeds/persian_deep_thinking_seeds.jsonl` with controlled oversampling
   (default 1x–3x max to prevent memorization) so core Persian counterexample & deep-thinking
   patterns are consistently anchored.
"""

from __future__ import annotations

import copy
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aaip.data.persian_cleaner import strip_code_segments
from aaip.data.thinking_formatter import (
    _THINK_TAG_RE,
    _strip_code_preserving_length,
    validate_think_tags,
)

_PERSIAN_LETTER_RE = re.compile(r"[\u0621-\u064a\u067e\u0686\u0698\u06a9\u06af\u06cc]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


@dataclass
class ThinkingBoostConfig:
    """Controls Persian deep-thinking purity and class balance."""

    min_persian_ratio_in_think: float = 0.65
    target_fa_think_ratio: float = 0.28
    max_fa_think_oversample: int = 3
    max_en_replay_ratio: float = 0.20
    max_en_think_share_of_replay: float = 0.30
    strip_historical_turn_thinking: bool = True
    seed_repeat: int = 2
    seed: int = 42


def extract_think_body(text: str) -> tuple[str | None, str]:
    """Return `(think_body, final_answer)` using code-safe index masking."""
    is_valid, has_think, _ = validate_think_tags(text)
    if not (is_valid and has_think):
        return None, text.strip()
    masked = _strip_code_preserving_length(text)
    matches = list(_THINK_TAG_RE.finditer(masked))
    if len(matches) != 2:
        return None, text.strip()
    open_m, close_m = matches[0], matches[1]
    return text[open_m.end() : close_m.start()].strip(), text[close_m.end() :].strip()


def persian_ratio_outside_code(text: str) -> float:
    """Fraction of Persian letters among (Persian + Latin letters) outside code blocks."""
    prose = strip_code_segments(text)
    fa = len(_PERSIAN_LETTER_RE.findall(prose))
    en = len(_LATIN_LETTER_RE.findall(prose))
    total = fa + en
    if total == 0:
        return 0.0
    return fa / total


def is_authentic_persian_thinking(
    assistant_text: str,
    *,
    min_persian_ratio: float = 0.65,
) -> tuple[bool, float]:
    """Verify a Persian thinking trace actually reasons in Persian (not English!)."""
    think_body, _ = extract_think_body(assistant_text)
    if think_body is None:
        return False, 0.0
    ratio = persian_ratio_outside_code(think_body)
    return ratio >= min_persian_ratio, round(ratio, 4)


def strip_historical_think_blocks(messages: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
    """Strip `<think>...</think>` from non-final assistant turns (official Qwen multi-turn rule).

    Preserves the final assistant turn's `<think>...</think>` intact so the model learns
    to think freshly given clean answer-only history.
    """
    assistant_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if len(assistant_indices) <= 1:
        return [dict(m) for m in messages], 0

    updated = [dict(m) for m in messages]
    stripped_count = 0
    for idx in assistant_indices[:-1]:
        think_body, final_answer = extract_think_body(updated[idx]["content"])
        if think_body is not None and final_answer:
            updated[idx]["content"] = final_answer
            stripped_count += 1
    return updated, stripped_count


def load_seed_records(seed_path: str | Path) -> list[dict[str, Any]]:
    """Load curated Persian Deep-Thinking seed records from JSONL."""
    path = Path(seed_path)
    if not path.exists():
        raise FileNotFoundError(f"Seed file not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def boost_and_balance_phase1_records(
    records: list[dict[str, Any]],
    cfg: ThinkingBoostConfig | None = None,
    *,
    seed_records: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter English-leaking Persian <think>, strip historical think, and balance ratios.

    Expects records already cleaned by `process_records()` (having `language`,
    `has_thinking`, `messages`).
    """
    c = cfg or ThinkingBoostConfig()
    rng = random.Random(c.seed)

    fa_think: list[dict[str, Any]] = []
    fa_direct: list[dict[str, Any]] = []
    en_think: list[dict[str, Any]] = []
    en_direct: list[dict[str, Any]] = []

    dropped_english_in_fa_think = 0
    historical_thinks_stripped = 0

    def _prepare_one(rec: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal dropped_english_in_fa_think, historical_thinks_stripped
        item = copy.deepcopy(rec)
        msgs = item["messages"]
        if c.strip_historical_turn_thinking:
            msgs, stripped = strip_historical_think_blocks(msgs)
            historical_thinks_stripped += stripped
            item["messages"] = msgs

        # Recompute final-turn thinking flag after historical stripping
        _, has_final_think, _ = validate_think_tags(msgs[-1]["content"])
        item["has_thinking"] = has_final_think

        if item.get("language") == "fa" and has_final_think:
            ok_fa, _ = is_authentic_persian_thinking(
                msgs[-1]["content"],
                min_persian_ratio=c.min_persian_ratio_in_think,
            )
            if not ok_fa:
                dropped_english_in_fa_think += 1
                return None
        return item

    for rec in records:
        prepared = _prepare_one(rec)
        if prepared is None:
            continue
        lang = prepared.get("language", "fa")
        if lang == "fa":
            (fa_think if prepared["has_thinking"] else fa_direct).append(prepared)
        else:
            (en_think if prepared["has_thinking"] else en_direct).append(prepared)

    # Keep gold seeds in separate buckets so they stay strictly capped at `seed_repeat`
    # and are NEVER multiplicatively re-oversampled (`seed_repeat * max_fa_think_oversample`).
    seed_fa_think: list[dict[str, Any]] = []
    seed_fa_direct: list[dict[str, Any]] = []
    seeds_added = 0
    if seed_records:
        repeat_n = max(1, min(int(c.seed_repeat), 5))
        for raw_seed in seed_records:
            prepared_seed = _prepare_one(raw_seed)
            if prepared_seed is None:
                continue
            for rep_idx in range(repeat_n):
                cloned = copy.deepcopy(prepared_seed)
                if rep_idx > 0:
                    cloned["id"] = f"{cloned['id']}#rep{rep_idx}"
                if cloned.get("language", "fa") == "fa":
                    (seed_fa_think if cloned["has_thinking"] else seed_fa_direct).append(cloned)
                else:
                    (en_think if cloned["has_thinking"] else en_direct).append(cloned)
                seeds_added += 1

    # Balance Persian thinking share toward `target_fa_think_ratio` with bounded oversampling
    # applied ONLY to corpus `fa_think` (not already-repeated seeds).
    fa_direct_all = fa_direct + seed_fa_direct
    fa_think_balanced = list(fa_think) + list(seed_fa_think)
    if fa_think and fa_direct_all and 0.0 < c.target_fa_think_ratio < 0.9:
        desired_fa_think = int(
            round((c.target_fa_think_ratio / (1.0 - c.target_fa_think_ratio)) * len(fa_direct_all))
        )
        max_corpus_allowed = len(fa_think) * max(1, c.max_fa_think_oversample)
        max_total_allowed = max_corpus_allowed + len(seed_fa_think)
        target_count = min(desired_fa_think, max_total_allowed)
        if target_count > len(fa_think_balanced):
            extra_needed = target_count - len(fa_think_balanced)
            pool = list(fa_think)
            rng.shuffle(pool)
            for idx in range(extra_needed):
                base_rec = pool[idx % len(pool)]
                cloned = copy.deepcopy(base_rec)
                cloned["id"] = f"{base_rec['id']}#boost{idx + 1}"
                fa_think_balanced.append(cloned)

    fa_all = fa_think_balanced + fa_direct_all
    rng.shuffle(fa_all)

    # Cap English replay total ratio AND English thinking share inside replay
    # so English <think> never dominates Persian <think>.
    en_all_selected: list[dict[str, Any]] = []
    if (en_think or en_direct) and fa_all and c.max_en_replay_ratio > 0:
        max_en_total = int(
            round((c.max_en_replay_ratio / (1.0 - c.max_en_replay_ratio)) * len(fa_all))
        )
        max_en_think = int(round(max_en_total * c.max_en_think_share_of_replay))
        # Also ensure English <think> never exceeds Persian <think> count when Persian <think> exists
        if fa_think_balanced:
            max_en_think = min(max_en_think, len(fa_think_balanced))

        rng.shuffle(en_think)
        rng.shuffle(en_direct)
        chosen_en_think = en_think[:max_en_think]
        remaining_en = max(0, max_en_total - len(chosen_en_think))
        chosen_en_direct = en_direct[:remaining_en]
        en_all_selected = chosen_en_think + chosen_en_direct
    elif not fa_all:
        en_all_selected = en_think + en_direct

    combined = fa_all + en_all_selected
    rng.shuffle(combined)

    fa_total = len(fa_all)
    en_total = len(en_all_selected)
    en_think_final = sum(1 for r in en_all_selected if r.get("has_thinking"))
    stats = {
        "input_total": len(records),
        "seeds_added": seeds_added,
        "dropped_english_in_fa_think": dropped_english_in_fa_think,
        "historical_thinks_stripped": historical_thinks_stripped,
        "output_total": len(combined),
        "fa_total": fa_total,
        "fa_think": len(fa_think_balanced),
        "fa_direct": len(fa_direct),
        "fa_think_ratio": round(len(fa_think_balanced) / fa_total, 4) if fa_total else 0.0,
        "en_replay_total": en_total,
        "en_replay_ratio": round(en_total / len(combined), 4) if combined else 0.0,
        "en_replay_think": en_think_final,
    }
    return combined, stats
