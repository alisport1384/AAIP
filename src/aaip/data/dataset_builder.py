"""Phase 1 dataset cleaning, validation, deduplication, and train/val split pipeline.

Handles both:
1. Single-config HF datasets using a `config` column (e.g. `amiralifirouzi/tiny-persian-sft-15k`).
2. Multi-config HF datasets using BuilderConfigs (e.g. `amiralifirouzi/Persian-SFT-102K`).
3. Plain instruction/output/reasoning dicts or pre-formatted `messages` records.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from aaip.data.persian_cleaner import (
    contains_translation_artifact,
    has_repetition_loop,
    has_unexpected_cjk,
    normalize_persian_text,
)
from aaip.data.thinking_formatter import (
    apply_system_prompt_policy,
    attach_reasoning,
    validate_think_tags,
)

TokenCounterFn = Callable[[list[dict[str, str]]], int]


@dataclass
class DatasetBuilderConfig:
    """Configuration for Phase 1 cleaning and filtering."""

    normalize_persian: bool = True
    drop_non_empty_qc_flags: bool = True
    drop_translation_artifacts: bool = True
    drop_repetition_loops: bool = True
    drop_unexpected_cjk: bool = True
    drop_uncensored_system_prompts: bool = True
    min_assistant_chars: int = 2
    max_seq_length: int = 2048
    fallback_chars_per_token_fa: float = 2.2
    fallback_chars_per_token_en: float = 3.8
    deduplicate: bool = True
    val_ratio: float = 0.05
    min_val_samples: int = 1
    max_val_samples: int = 500
    seed: int = 42


@dataclass
class BuildReport:
    """Transparent audit summary of kept vs dropped records."""

    total_seen: int = 0
    kept: int = 0
    kept_thinking: int = 0
    kept_direct: int = 0
    kept_multiturn: int = 0
    kept_by_language: Counter[str] = field(default_factory=Counter)
    dropped_reasons: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_seen": self.total_seen,
            "kept": self.kept,
            "kept_thinking": self.kept_thinking,
            "kept_direct": self.kept_direct,
            "kept_multiturn": self.kept_multiturn,
            "kept_by_language": dict(self.kept_by_language),
            "dropped_reasons": dict(self.dropped_reasons),
        }


def _estimate_tokens(messages: list[dict[str, str]], language: str, cfg: DatasetBuilderConfig) -> int:
    """Conservative token estimator when a Hugging Face tokenizer is not passed."""
    total_chars = sum(len(m.get("content", "")) + 16 for m in messages)
    cpt = cfg.fallback_chars_per_token_en if language == "en" else cfg.fallback_chars_per_token_fa
    return int(math.ceil(total_chars / max(cpt, 0.5))) + 12


def _extract_raw_messages(record: dict[str, Any]) -> list[dict[str, str]] | None:
    """Extract normalized chat messages from either `messages` or `instruction`/`output` schema."""
    raw_messages = record.get("messages")
    if isinstance(raw_messages, list) and raw_messages:
        extracted: list[dict[str, str]] = []
        for item in raw_messages:
            if not isinstance(item, dict):
                return None
            role = str(item.get("role", "")).strip().lower()
            content = item.get("content")
            if content is None:
                return None
            extracted.append({"role": role, "content": str(content)})
        return extracted

    instruction = record.get("instruction")
    output = record.get("output")
    if instruction is not None and output is not None:
        user_msg = str(instruction).strip()
        inp = str(record.get("input", "") or "").strip()
        if inp:
            user_msg = f"{user_msg}\n\n{inp}"
        return [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": str(output)},
        ]

    return None


def _validate_role_sequence(messages: list[dict[str, str]]) -> tuple[bool, str]:
    """Enforce valid Qwen ChatML alternation: [optional system], user, assistant, ..."""
    if not messages:
        return False, "empty_messages"

    start = 0
    if messages[0]["role"] == "system":
        start = 1

    dialog = messages[start:]
    if len(dialog) < 2:
        return False, "too_few_turns"
    if len(dialog) % 2 != 0:
        return False, "odd_turn_count"

    for idx, msg in enumerate(dialog):
        expected_role = "user" if idx % 2 == 0 else "assistant"
        if msg["role"] != expected_role:
            return False, f"invalid_role_order_at_{idx}:{msg['role']}"
        if not msg["content"].strip():
            return False, f"empty_{expected_role}_content"

    return True, "ok"


def _fingerprint_dialog(messages: list[dict[str, str]]) -> str:
    """Hash normalized user+assistant turns for exact/near-exact deduplication."""
    dialog_str = "\n".join(
        f"{m['role']}:{' '.join(m['content'].split())}"
        for m in messages
        if m["role"] in ("user", "assistant")
    )
    return hashlib.sha256(dialog_str.encode("utf-8")).hexdigest()


def _infer_language(record: dict[str, Any], default_lang: str = "fa") -> str:
    lang = str(record.get("language") or "").strip().lower()
    if lang in ("fa", "en"):
        return lang
    cfg_val = str(record.get("config") or "").strip().lower()
    if cfg_val == "fa_replay":
        return "en"
    if cfg_val == "fa":
        return "fa"
    return default_lang


def _has_non_empty_qc_flags(qc_flags: Any) -> bool:
    """Safely detect non-empty qc_flags across list, tuple, set, ndarray, or string."""
    if qc_flags is None:
        return False
    if isinstance(qc_flags, str):
        cleaned = qc_flags.strip()
        return cleaned not in ("", "[]", "none", "null")
    try:
        return len(qc_flags) > 0
    except TypeError:
        return bool(qc_flags)


def process_records(
    records: Iterable[dict[str, Any]],
    config: DatasetBuilderConfig | None = None,
    *,
    default_language: str = "fa",
    token_counter: TokenCounterFn | None = None,
) -> tuple[list[dict[str, Any]], BuildReport]:
    """Clean, validate, format <think>, deduplicate, and length-filter records."""
    cfg = config or DatasetBuilderConfig()
    report = BuildReport()
    cleaned_records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for record in records:
        report.total_seen += 1

        # 1. QC flags check
        if cfg.drop_non_empty_qc_flags and _has_non_empty_qc_flags(record.get("qc_flags")):
            report.dropped_reasons["non_empty_qc_flags"] += 1
            continue

        # 2. Extract messages
        raw_messages = _extract_raw_messages(record)
        if not raw_messages:
            report.dropped_reasons["unparseable_schema"] += 1
            continue

        language = _infer_language(record, default_lang=default_language)

        # 3. Normalize text per message (code blocks are protected!)
        normalized_messages: list[dict[str, str]] = []
        for msg in raw_messages:
            content = msg["content"]
            if cfg.normalize_persian:
                content = normalize_persian_text(content)
            else:
                content = content.strip()
            normalized_messages.append({"role": msg["role"], "content": content})

        ok_roles, role_reason = _validate_role_sequence(normalized_messages)
        if not ok_roles:
            report.dropped_reasons[role_reason] += 1
            continue

        # 4. Validate and attach thinking blocks across assistant turns
        assistant_indices = [
            i for i, m in enumerate(normalized_messages) if m["role"] == "assistant"
        ]
        row_reasoning = record.get("reasoning")
        if isinstance(row_reasoning, str) and cfg.normalize_persian:
            row_reasoning = normalize_persian_text(row_reasoning)
        elif not isinstance(row_reasoning, str):
            row_reasoning = None

        record_has_thinking = False
        think_failed_reason: str | None = None

        for turn_pos, msg_idx in enumerate(assistant_indices):
            is_last_assistant = turn_pos == len(assistant_indices) - 1
            # Only attach row-level `reasoning` column on single-assistant conversations
            # to avoid wrongly attributing reasoning across multi-turn histories.
            candidate_reasoning = (
                row_reasoning if (is_last_assistant and len(assistant_indices) == 1) else None
            )
            formatted, has_think, status = attach_reasoning(
                normalized_messages[msg_idx]["content"],
                reasoning=candidate_reasoning,
            )
            if formatted is None:
                think_failed_reason = status
                break
            normalized_messages[msg_idx]["content"] = formatted
            if has_think:
                record_has_thinking = True

        if think_failed_reason is not None:
            report.dropped_reasons[f"think_error:{think_failed_reason}"] += 1
            continue

        # 5. Content quality filters (artifacts, repetition loops, unexpected CJK, min length)
        all_user_text = "\n".join(
            m["content"] for m in normalized_messages if m["role"] == "user"
        )
        all_assistant_text = "\n".join(
            m["content"] for m in normalized_messages if m["role"] == "assistant"
        )

        if len(all_assistant_text.strip()) < cfg.min_assistant_chars:
            report.dropped_reasons["assistant_too_short"] += 1
            continue

        if cfg.drop_translation_artifacts and (
            contains_translation_artifact(all_user_text)
            or contains_translation_artifact(all_assistant_text)
        ):
            report.dropped_reasons["translation_artifact"] += 1
            continue

        if cfg.drop_repetition_loops and has_repetition_loop(all_assistant_text):
            report.dropped_reasons["repetition_loop"] += 1
            continue

        if cfg.drop_unexpected_cjk and language == "fa":
            if has_unexpected_cjk(all_user_text, all_assistant_text):
                report.dropped_reasons["unexpected_cjk"] += 1
                continue

        # 6. System prompt policy (preserve persona prompts, standardize generic/missing ones)
        final_messages, sys_action = apply_system_prompt_policy(
            normalized_messages,
            language=language,
            has_thinking=record_has_thinking,
            drop_uncensored=cfg.drop_uncensored_system_prompts,
        )
        if final_messages is None:
            report.dropped_reasons[sys_action] += 1
            continue

        # Final sanity check on last assistant think tags
        last_ok, _, last_reason = validate_think_tags(final_messages[-1]["content"])
        if not last_ok:
            report.dropped_reasons[f"final_think_check:{last_reason}"] += 1
            continue

        # 7. Deduplication
        if cfg.deduplicate:
            fp = _fingerprint_dialog(final_messages)
            if fp in seen_hashes:
                report.dropped_reasons["duplicate"] += 1
                continue
            seen_hashes.add(fp)

        # 8. Token length check: DROP over-length examples instead of truncating off the answer!
        if token_counter is not None:
            token_len = token_counter(final_messages)
        else:
            token_len = _estimate_tokens(final_messages, language=language, cfg=cfg)

        if token_len > cfg.max_seq_length:
            report.dropped_reasons["exceeds_max_seq_length"] += 1
            continue

        is_multiturn = len(assistant_indices) > 1
        cleaned_records.append(
            {
                "id": str(record.get("id", f"row-{report.total_seen}")),
                "source": str(record.get("source", "unknown")),
                "language": language,
                "has_thinking": record_has_thinking,
                "is_multiturn": is_multiturn,
                "estimated_tokens": token_len,
                "messages": final_messages,
            }
        )

        report.kept += 1
        report.kept_by_language[language] += 1
        if record_has_thinking:
            report.kept_thinking += 1
        else:
            report.kept_direct += 1
        if is_multiturn:
            report.kept_multiturn += 1

    return cleaned_records, report


def split_train_val(
    records: list[dict[str, Any]],
    *,
    val_ratio: float = 0.05,
    min_val_samples: int = 1,
    max_val_samples: int = 500,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic stratified train/val split by (language, has_thinking)."""
    if len(records) < 2:
        return list(records), []

    rng = random.Random(seed)
    buckets: dict[tuple[str, bool], list[dict[str, Any]]] = {}
    for rec in records:
        key = (rec.get("language", "fa"), bool(rec.get("has_thinking", False)))
        buckets.setdefault(key, []).append(rec)

    target_val = int(round(len(records) * val_ratio))
    target_val = max(min_val_samples, min(max_val_samples, target_val))
    target_val = min(target_val, len(records) - 1)

    train_out: list[dict[str, Any]] = []
    val_out: list[dict[str, Any]] = []

    for key in sorted(buckets.keys()):
        bucket = list(buckets[key])
        rng.shuffle(bucket)
        proportion = len(bucket) / len(records)
        n_val = int(round(target_val * proportion))
        if n_val == 0 and len(bucket) >= 2 and len(val_out) < target_val:
            n_val = 1
        n_val = min(n_val, len(bucket) - 1)
        val_out.extend(bucket[:n_val])
        train_out.extend(bucket[n_val:])

    # Ensure exact cap if rounding pushed slightly above target_val
    rng.shuffle(val_out)
    if len(val_out) > target_val:
        overflow = val_out[target_val:]
        val_out = val_out[:target_val]
        train_out.extend(overflow)

    # Fallback: if every bucket had size 1 so stratified pass yielded fewer than target_val,
    # pull from train_out while keeping at least 1 training item.
    rng.shuffle(train_out)
    while len(val_out) < target_val and len(train_out) > 1:
        val_out.append(train_out.pop())

    return train_out, val_out


def load_hf_source(source_cfg: dict[str, Any], seed: int = 42) -> list[dict[str, Any]]:
    """Safely load a Hugging Face dataset source supporting both BuilderConfigs and column filters.

    Avoids the `tiny-persian-sft-15k` BuilderConfig bug by only passing `hf_subset`
    when explicitly configured (e.g. "default" vs "fa"), and applying `config_column`
    filtering afterward.
    """
    from datasets import load_dataset  # Lazy import so unit tests work offline without datasets

    hf_id = source_cfg["hf_id"]
    hf_subset = source_cfg.get("hf_subset")
    split = source_cfg.get("split", "train")

    if hf_subset:
        ds = load_dataset(hf_id, hf_subset, split=split)
    else:
        ds = load_dataset(hf_id, split=split)

    config_col = source_cfg.get("config_column")
    config_val = source_cfg.get("config_value")
    if config_col and config_val is not None:
        ds = ds.filter(lambda row: row.get(config_col) == config_val)

    max_samples = source_cfg.get("max_samples")
    if max_samples and len(ds) > max_samples:
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    return [dict(row) for row in ds]


def save_jsonl(records: Iterable[dict[str, Any]], output_path: str | Path) -> int:
    """Write records to UTF-8 JSONL preserving Persian characters unescaped."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count
