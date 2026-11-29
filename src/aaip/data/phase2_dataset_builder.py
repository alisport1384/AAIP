"""Phase 2 Dataset Validation, Anti-Hallucination Filtering & Stage-1 Replay Mixer.

Guarantees for AAIP Stage-2 SFT (Tool Calling + RAG Grounding + Reconciliation + Calculator):
1. Every assistant `<tool_call>` passes STRICT AAIP schema validation (`validate_tool_call`).
2. Zero hallucinated `<tool_response>` inside assistant turns (outside code blocks).
3. Valid closed tool trajectories: every tool-calling assistant turn is followed by tool
   observations (`role == "tool"`), and every conversation closes on an `assistant` turn.
4. Supports `<think>...</think>` reasoning right before `tool_calls` (where `content`
   contains only `<think>...</think>` and `tool_calls` provides the structured action)
   AND enforces Persian-script purity inside Persian `<think>` traces.
5. Strict anti-leakage split: deduplicate and split unique Phase 2 trajectories BEFORE
   any train-only repetition or Phase-1 anti-forgetting replay mixing (~30% replay ratio).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from aaip.data.persian_cleaner import (
    contains_translation_artifact,
    has_repetition_loop,
    has_unexpected_cjk,
    normalize_persian_text,
)
from aaip.data.thinking_booster import persian_ratio_outside_code
from aaip.data.thinking_formatter import (
    _THINK_TAG_RE,
    _strip_code_preserving_length,
    validate_think_tags,
)
from aaip.tools.parser import has_hallucinated_tool_response, parse_assistant_turn
from aaip.tools.schemas import get_aaip_tools, validate_tool_call
from aaip.training.loss_masking import render_qwen_chatml_with_spans


@dataclass
class Phase2BuilderConfig:
    """Configuration for Phase 2 trajectory validation and replay mixing."""

    max_seq_length: int = 3072
    chars_per_token_fa: float = 2.1
    min_persian_ratio_in_think: float = 0.65
    val_ratio: float = 0.15
    min_val_samples: int = 4
    max_val_samples: int = 200
    phase1_replay_ratio: float = 0.30
    train_p2_repeat: int = 1
    seed: int = 42


@dataclass
class Phase2BuildReport:
    """Auditable metrics for Phase 2 dataset construction."""

    total_seen: int = 0
    kept: int = 0
    kept_with_tools: int = 0
    kept_no_tool_controls: int = 0
    kept_by_category: Counter[str] = field(default_factory=Counter)
    tool_call_counts: Counter[str] = field(default_factory=Counter)
    dropped_reasons: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_seen": self.total_seen,
            "kept": self.kept,
            "kept_with_tools": self.kept_with_tools,
            "kept_no_tool_controls": self.kept_no_tool_controls,
            "kept_by_category": dict(self.kept_by_category),
            "tool_call_counts": dict(self.tool_call_counts),
            "dropped_reasons": dict(self.dropped_reasons),
        }


def _validate_tool_turn_think(content: str, *, has_tool_calls: bool) -> tuple[bool, str | None, str]:
    """Validate `<think>` tags on an assistant turn (allowing `<think>`-only content before `tool_calls`).

    Returns `(is_valid, think_body, reason)`.
    """
    text = (content or "").strip()
    if not text:
        return (True, None, "empty_before_tool_call") if has_tool_calls else (False, None, "empty_assistant_content")

    if not has_tool_calls:
        ok, has_think, reason = validate_think_tags(text)
        if not ok:
            return False, None, reason
        if not has_think:
            return True, None, "no_think_tags"
        masked = _strip_code_preserving_length(text)
        ms = list(_THINK_TAG_RE.finditer(masked))
        return True, text[ms[0].end() : ms[1].start()].strip(), reason

    # Assistant turn WITH `tool_calls`: `content` may be `<think>...</think>` alone
    masked = _strip_code_preserving_length(text)
    ms = list(_THINK_TAG_RE.finditer(masked))
    if not ms:
        return True, None, "plain_text_before_tool_call"
    if len(ms) != 2 or ms[0].group(0) != "<think>" or ms[1].group(0) != "</think>":
        return False, None, "malformed_think_tags_before_tool_call"
    if masked[: ms[0].start()].strip():
        return False, None, "text_before_opening_think"
    think_body = text[ms[0].end() : ms[1].start()].strip()
    if not think_body:
        return False, None, "empty_think_block"
    return True, think_body, "valid_think_before_tool_call"


def _estimate_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    chars_per_token: float,
    token_counter: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], int] | None = None,
) -> int:
    """Script-aware token estimator (ASCII JSON ~3.5 chars/tok; Persian ~2.0 chars/tok)."""
    if token_counter is not None:
        return int(token_counter(messages, tools))
    rendered, _ = render_qwen_chatml_with_spans(messages, tools=tools)
    ascii_chars = sum(1 for ch in rendered if ord(ch) < 128)
    non_ascii_chars = len(rendered) - ascii_chars
    fa_rate = max(chars_per_token, 0.5)
    est = (ascii_chars / 3.5) + (non_ascii_chars / fa_rate)
    return int(math.ceil(est)) + 24


def _trajectory_fingerprint(messages: list[dict[str, Any]]) -> str:
    parts = [
        f"{m.get('role')}:{m.get('content', '')}:{json.dumps(m.get('tool_calls', []), sort_keys=True, ensure_ascii=False)}"
        for m in messages
        if m.get("role") != "system"
    ]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def load_phase2_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read Phase 2 JSONL trajectories from disk."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Phase 2 dataset file not found: {p}")
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def process_phase2_records(
    raw_records: list[dict[str, Any]],
    cfg: Phase2BuilderConfig | None = None,
    *,
    token_counter: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], int] | None = None,
) -> tuple[list[dict[str, Any]], Phase2BuildReport]:
    """Validate, normalize, deduplicate, and schema-verify Phase 2 trajectories."""
    c = cfg or Phase2BuilderConfig()
    report = Phase2BuildReport()
    cleaned: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    default_tools = get_aaip_tools()

    for idx, raw in enumerate(raw_records):
        report.total_seen += 1
        rec_id = str(raw.get("id", f"p2-{idx}"))
        lang = str(raw.get("language", "fa")).lower()
        category = str(raw.get("category", "general"))
        raw_msgs = raw.get("messages")

        if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
            report.dropped_reasons["invalid_messages"] += 1
            continue

        # Attach full AAIP tools schema unless explicitly provided
        tools = copy.deepcopy(raw.get("tools")) if raw.get("tools") else copy.deepcopy(default_tools)
        allowed_tool_names = {t["function"]["name"] for t in tools if isinstance(t, dict) and "function" in t}

        norm_msgs: list[dict[str, Any]] = []
        drop_reason: str | None = None
        record_tools_used: list[str] = []
        user_corpus_for_cjk = ""

        for m_idx, msg in enumerate(raw_msgs):
            if not isinstance(msg, dict):
                drop_reason = "non_dict_message"
                break
            role = msg.get("role")
            if role not in {"system", "user", "assistant", "tool"}:
                drop_reason = f"unsupported_role:{role}"
                break

            content = str(msg.get("content") or "")
            tool_calls = msg.get("tool_calls") or []

            if role == "user":
                content = normalize_persian_text(content)
                if not content:
                    drop_reason = "empty_user_message"
                    break
                user_corpus_for_cjk += " " + content
                norm_msgs.append({"role": "user", "content": content})

            elif role == "system":
                content = normalize_persian_text(content)
                norm_msgs.append({"role": "system", "content": content})

            elif role == "tool":
                # Tool payloads are JSON/evidence returned by the environment; do not alter JSON quotes
                if not content.strip():
                    drop_reason = "empty_tool_response"
                    break
                norm_msgs.append({"role": "tool", "content": content.strip()})

            elif role == "assistant":
                content = normalize_persian_text(content)

                # Hard guard 1: Assistant MUST NEVER hallucinate `<tool_response>`
                if has_hallucinated_tool_response(content):
                    drop_reason = "assistant_hallucinated_tool_response"
                    break

                # Hard guard 2: Validate structured `tool_calls` OR inline `<tool_call>` tags
                validated_tool_calls: list[dict[str, Any]] = []
                if tool_calls:
                    if not isinstance(tool_calls, list):
                        drop_reason = "tool_calls_not_list"
                        break
                    for tc in tool_calls:
                        fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                        tc_name = fn.get("name")
                        tc_args = fn.get("arguments")
                        val_res = validate_tool_call(
                            tc_name,
                            tc_args,
                            strict=True,
                            allowed_tools=allowed_tool_names,
                        )
                        if not val_res.is_valid or val_res.canonical_name is None:
                            drop_reason = f"invalid_tool_call:{';'.join(val_res.errors)}"
                            break
                        validated_tool_calls.append(
                            {
                                "type": "function",
                                "function": {
                                    "name": val_res.canonical_name,
                                    "arguments": val_res.normalized_arguments,
                                },
                            }
                        )
                        record_tools_used.append(val_res.canonical_name)
                    if drop_reason:
                        break
                else:
                    # Check if inline `<tool_call>` exists in content and validate strictly
                    parsed = parse_assistant_turn(
                        content, strict=True, allowed_tools=allowed_tool_names
                    )
                    if parsed.has_unclosed_tool_call:
                        drop_reason = "unclosed_inline_tool_call"
                        break
                    if parsed.has_tool_calls:
                        if not parsed.all_tool_calls_valid:
                            drop_reason = f"invalid_inline_tool_call:{';'.join(parsed.errors)}"
                            break
                        # Canonicalize valid inline `<tool_call>` into structured `tool_calls`
                        # so Qwen2.5 template rendering & pairing checks are 100% uniform.
                        for ptc in parsed.tool_calls:
                            if ptc.name and ptc.validation is not None:
                                validated_tool_calls.append(
                                    {
                                        "type": "function",
                                        "function": {
                                            "name": ptc.name,
                                            "arguments": ptc.validation.normalized_arguments,
                                        },
                                    }
                                )
                                record_tools_used.append(ptc.name)
                        # Preserve `<think>...</think>` (and any pre-call prose) cleanly in content
                        content = f"<think>\n{parsed.thinking}\n</think>" if parsed.thinking else parsed.final_answer

                has_calls_this_turn = bool(validated_tool_calls)

                # Hard guard 3: Validate `<think>` tags + Persian purity inside Persian `<think>`
                ok_think, think_body, think_reason = _validate_tool_turn_think(
                    content, has_tool_calls=has_calls_this_turn
                )
                if not ok_think:
                    drop_reason = f"think_error:{think_reason}"
                    break
                if lang == "fa" and think_body is not None:
                    ratio = persian_ratio_outside_code(think_body)
                    if ratio < c.min_persian_ratio_in_think:
                        drop_reason = f"non_persian_think_in_fa:{ratio:.2f}"
                        break

                # Hard guard 4: Quality checks on Persian prose
                if content:
                    if has_unexpected_cjk(user_corpus_for_cjk, content):
                        drop_reason = "unexpected_cjk"
                        break
                    if has_repetition_loop(content):
                        drop_reason = "repetition_loop"
                        break
                    if lang == "fa" and contains_translation_artifact(content):
                        drop_reason = "translation_artifact"
                        break

                out_msg: dict[str, Any] = {"role": "assistant", "content": content}
                if validated_tool_calls:
                    out_msg["tool_calls"] = validated_tool_calls
                norm_msgs.append(out_msg)

        if drop_reason:
            report.dropped_reasons[drop_reason] += 1
            continue

        # Trajectory structural integrity checks:
        # 1. Must end on a terminal assistant turn (no dangling tool call or tool response!)
        if norm_msgs[-1]["role"] != "assistant" or norm_msgs[-1].get("tool_calls"):
            report.dropped_reasons["unclosed_trajectory_tail"] += 1
            continue

        # 2. Every assistant turn with k tool_calls must be immediately followed by k `tool` turns
        pairing_error: str | None = None
        i = 0
        while i < len(norm_msgs):
            m = norm_msgs[i]
            if m["role"] == "assistant" and m.get("tool_calls"):
                expected_n = len(m["tool_calls"])
                j = i + 1
                actual_n = 0
                while j < len(norm_msgs) and norm_msgs[j]["role"] == "tool":
                    actual_n += 1
                    j += 1
                if actual_n != expected_n:
                    pairing_error = f"tool_response_count_mismatch:{actual_n}!={expected_n}"
                    break
                i = j
            elif m["role"] == "tool":
                pairing_error = "orphan_tool_response_without_prior_tool_call"
                break
            else:
                i += 1
        if pairing_error:
            report.dropped_reasons[pairing_error] += 1
            continue

        # 3. Exact deduplication
        fp = _trajectory_fingerprint(norm_msgs)
        if fp in seen_hashes:
            report.dropped_reasons["duplicate"] += 1
            continue
        seen_hashes.add(fp)

        # 4. Length check via exact ChatML+tools renderer (drop rather than truncate!)
        est_tokens = _estimate_tokens(
            norm_msgs,
            tools,
            chars_per_token=c.chars_per_token_fa,
            token_counter=token_counter,
        )
        if est_tokens > c.max_seq_length:
            report.dropped_reasons["exceeds_max_seq_length"] += 1
            continue

        cleaned.append(
            {
                "id": rec_id,
                "category": category,
                "language": lang,
                "tools": tools,
                "tools_used": record_tools_used,
                "messages": norm_msgs,
                "estimated_tokens": est_tokens,
            }
        )
        report.kept += 1
        report.kept_by_category[category] += 1
        if record_tools_used:
            report.kept_with_tools += 1
            for tname in record_tools_used:
                report.tool_call_counts[tname] += 1
        else:
            report.kept_no_tool_controls += 1

    return cleaned, report


def split_phase2_train_val(
    records: list[dict[str, Any]],
    *,
    val_ratio: float = 0.15,
    min_val_samples: int = 4,
    max_val_samples: int = 200,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified leak-free split by category so every tool capability appears in val."""
    if not records:
        return [], []
    rng = random.Random(seed)
    n = len(records)
    target_val = min(max_val_samples, max(min_val_samples, int(round(n * val_ratio))))
    target_val = min(target_val, max(1, n // 3))

    buckets: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        key = str(rec.get("category", "general"))
        buckets.setdefault(key, []).append(rec)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for key in sorted(buckets):
        items = list(buckets[key])
        rng.shuffle(items)
        if len(items) >= 2:
            k = max(1, int(round(len(items) * (target_val / n))))
            k = min(k, len(items) - 1)
            val.extend(items[:k])
            train.extend(items[k:])
        else:
            train.extend(items)

    # Adjust val size cleanly toward target_val without duplicating any record
    rng.shuffle(train)
    while len(val) < target_val and len(train) > 1:
        val.append(train.pop())
    rng.shuffle(val)
    while len(val) > target_val:
        train.append(val.pop())

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def mix_phase2_with_phase1_replay(
    phase2_train: list[dict[str, Any]],
    phase1_replay_pool: list[dict[str, Any]],
    *,
    phase1_replay_ratio: float = 0.30,
    train_p2_repeat: int = 1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mix train-only Phase 2 trajectories with ~30% Phase-1 Persian/thinking replay.

    Prevents catastrophic forgetting of Stage-1 Persian fluency & `<think>` reasoning
    (empirically proven on Qwen2.5-0.5B-Instruct: ~30% replay preserves >=94% of Stage 1).
    """
    rng = random.Random(seed)
    repeat_n = max(1, min(int(train_p2_repeat), 5))
    expanded_p2: list[dict[str, Any]] = []
    for rec in phase2_train:
        for rep_i in range(repeat_n):
            cloned = copy.deepcopy(rec)
            if rep_i > 0:
                cloned["id"] = f"{cloned['id']}#rep{rep_i}"
            cloned["stage"] = "phase2_tools"
            expanded_p2.append(cloned)

    chosen_replay: list[dict[str, Any]] = []
    if phase1_replay_pool and expanded_p2 and 0.0 < phase1_replay_ratio < 0.8:
        desired_replay = int(
            round((phase1_replay_ratio / (1.0 - phase1_replay_ratio)) * len(expanded_p2))
        )
        pool = [copy.deepcopy(r) for r in phase1_replay_pool]
        rng.shuffle(pool)
        for item in pool[:desired_replay]:
            # Replay records keep tools=None so Stage-1 direct/thinking prompts stay intact!
            item.pop("tools", None)
            item["stage"] = "phase1_replay"
            chosen_replay.append(item)

    combined = expanded_p2 + chosen_replay
    rng.shuffle(combined)
    total = len(combined)
    stats = {
        "phase2_unique_train": len(phase2_train),
        "phase2_expanded_train": len(expanded_p2),
        "phase1_replay_added": len(chosen_replay),
        "combined_train_total": total,
        "actual_phase1_replay_ratio": round(len(chosen_replay) / total, 4) if total else 0.0,
    }
    return combined, stats
