"""Unit & counterexample tests for AAIP Cycle 4: Thinking Booster, Gold Seeds & Chat Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from aaip.data.dataset_builder import DatasetBuilderConfig, process_records, split_train_val
from aaip.data.thinking_booster import (
    ThinkingBoostConfig,
    boost_and_balance_phase1_records,
    is_authentic_persian_thinking,
    load_seed_records,
    strip_historical_think_blocks,
)
from aaip.eval.evaluate_phase1 import load_benchmark, score_response
from aaip.inference.chat_engine import (
    AAIPChatEngine,
    ChatEngineConfig,
    SamplingProfile,
    parse_mode_directive,
    parse_model_output,
    should_deep_think,
)
from aaip.inference.session_store import ChatSession, SessionStore

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Gold Seed Pack & Persian Deep-Thinking Purity Counterexamples
# ---------------------------------------------------------------------------


def test_gold_persian_deep_thinking_seeds_pass_all_quality_and_purity_gates() -> None:
    seed_path = REPO_ROOT / "data" / "seeds" / "persian_deep_thinking_seeds.jsonl"
    raw_seeds = load_seed_records(seed_path)
    assert len(raw_seeds) == 24

    cleaned, report = process_records(raw_seeds, DatasetBuilderConfig(max_seq_length=2048))
    assert report.kept == 24
    assert report.dropped_reasons == {}
    assert report.kept_thinking >= 15
    assert report.kept_multiturn >= 4

    for rec in cleaned:
        if rec["has_thinking"]:
            ok_fa, ratio = is_authentic_persian_thinking(rec["messages"][-1]["content"])
            assert ok_fa is True, f"Seed {rec['id']} failed Persian thinking purity (ratio={ratio})"


def test_rejects_english_thinking_inside_persian_sample() -> None:
    """Counterexample (like nassimjp/Farsi-Reasoning-SFT): Persian prompt, English <think>."""
    fake_fa_think = (
        "<think>\n"
        "The user asks in Persian what 10 plus y means. Let's translate word by word "
        "and explain the algebraic expression carefully in English first.\n"
        "</think>\n\n"
        "عبارت «ده به اضافه y» معادل 10 + y است."
    )
    ok_fake, ratio_fake = is_authentic_persian_thinking(fake_fa_think, min_persian_ratio=0.65)
    assert ok_fake is False
    assert ratio_fake < 0.2

    # Genuine Persian thinking with inline Python code MUST still pass
    real_fa_think = (
        "<think>\n"
        "۱. برای بررسی پالیندرم رشته را با `cleaned[::-1]` مقایسه می‌کنیم.\n"
        "۲. همچنین حروف بزرگ و فاصله‌ها را پیش از مقایسه حذف می‌کنیم.\n"
        "</think>\n\n"
        "این تابع پالیندرم را بررسی می‌کند."
    )
    ok_real, ratio_real = is_authentic_persian_thinking(real_fa_think, min_persian_ratio=0.65)
    assert ok_real is True
    assert ratio_real >= 0.85


def test_strip_historical_think_blocks_preserves_final_turn_only() -> None:
    """Counterexample: Multi-turn training data must match inference (no historical <think>)."""
    msgs = [
        {"role": "system", "content": "تو AAIP هستی."},
        {"role": "user", "content": "سوال اول"},
        {"role": "assistant", "content": "<think>\nتفکر نوبت اول\n</think>\n\nپاسخ اول."},
        {"role": "user", "content": "سوال دوم"},
        {"role": "assistant", "content": "<think>\nتفکر نوبت دوم\n</think>\n\nپاسخ دوم."},
        {"role": "user", "content": "سوال سوم"},
        {"role": "assistant", "content": "<think>\nتفکر نوبت سوم\n</think>\n\nپاسخ سوم."},
    ]
    updated, stripped = strip_historical_think_blocks(msgs)
    assert stripped == 2
    assert updated[2]["content"] == "پاسخ اول."
    assert updated[4]["content"] == "پاسخ دوم."
    assert "<think>" in updated[6]["content"] and "تفکر نوبت سوم" in updated[6]["content"]


def test_thinking_booster_balances_fa_think_caps_en_think_and_avoids_val_leakage() -> None:
    """Counterexample: Boosting MUST happen ONLY on train after split, and EN <think> cannot dominate FA <think>."""
    # Simulate tiny-persian-sft-15k imbalance: low FA think (~10%), high EN replay think (~80%)
    raw_pool: list[dict[str, Any]] = []
    for i in range(4):
        raw_pool.append(
            {
                "id": f"fa-think-{i}",
                "language": "fa",
                "has_thinking": True,
                "messages": [
                    {"role": "system", "content": "AAIP"},
                    {"role": "user", "content": f"تحلیل مسئله {i}"},
                    {"role": "assistant", "content": f"<think>\nگام اول تحلیل فارسی مسئله {i}.\n</think>\n\nپاسخ {i}."},
                ],
            }
        )
    # Add 1 fake-Persian English-thinking row that must be dropped
    raw_pool.append(
        {
            "id": "fa-fake-en-think",
            "language": "fa",
            "has_thinking": True,
            "messages": [
                {"role": "system", "content": "AAIP"},
                {"role": "user", "content": "چرا آسمان آبی است؟"},
                {"role": "assistant", "content": "<think>\nRayleigh scattering makes the sky blue.\n</think>\n\nپراکنش رایلی."},
            ],
        }
    )
    for i in range(30):
        raw_pool.append(
            {
                "id": f"fa-direct-{i}",
                "language": "fa",
                "has_thinking": False,
                "messages": [
                    {"role": "system", "content": "AAIP"},
                    {"role": "user", "content": f"سوال مستقیم {i}"},
                    {"role": "assistant", "content": f"پاسخ مستقیم فارسی شماره {i}."},
                ],
            }
        )
    for i in range(20):
        raw_pool.append(
            {
                "id": f"en-think-{i}",
                "language": "en",
                "has_thinking": True,
                "messages": [
                    {"role": "system", "content": "AAIP"},
                    {"role": "user", "content": f"Solve problem {i}"},
                    {"role": "assistant", "content": f"<think>\nStep 1 for {i}.\n</think>\n\nAnswer {i}."},
                ],
            }
        )

    # Split FIRST on unique pool, boost ONLY train!
    train_unique, val_unique = split_train_val(raw_pool, val_ratio=0.15, min_val_samples=4, seed=42)
    val_base_ids = {r["id"] for r in val_unique}

    boosted_train, stats = boost_and_balance_phase1_records(
        train_unique,
        ThinkingBoostConfig(
            target_fa_think_ratio=0.28,
            max_fa_think_oversample=3,
            max_en_replay_ratio=0.20,
            max_en_think_share_of_replay=0.30,
        ),
    )

    assert stats["dropped_english_in_fa_think"] <= 1
    assert stats["fa_think_ratio"] > 0.20
    assert stats["en_replay_ratio"] <= 0.25
    assert stats["en_replay_think"] <= stats["fa_think"]

    # Zero leakage: no boosted copy's base ID appears in val_unique!
    train_base_ids = {r["id"].split("#", 1)[0] for r in boosted_train}
    assert len(train_base_ids & val_base_ids) == 0

    # Counterexample: Gold seeds must NEVER be double-oversampled (seed_repeat * max_fa_think_oversample)
    seed_sample = [
        {
            "id": "gold-seed-1",
            "language": "fa",
            "has_thinking": True,
            "messages": [
                {"role": "system", "content": "AAIP"},
                {"role": "user", "content": "یک معمای منطقی فارسی حل کن"},
                {"role": "assistant", "content": "<think>\nگام اول و دوم تحلیل فارسی.\n</think>\n\nپاسخ دقیق."},
            ],
        }
    ]
    boosted_with_seeds, _ = boost_and_balance_phase1_records(
        train_unique,
        ThinkingBoostConfig(
            target_fa_think_ratio=0.45,
            max_fa_think_oversample=3,
            seed_repeat=2,
        ),
        seed_records=seed_sample,
    )
    gold_occurrences = [r for r in boosted_with_seeds if r["id"].split("#", 1)[0] == "gold-seed-1"]
    assert len(gold_occurrences) == 2  # Strictly capped at seed_repeat, never 2*3=6!


# ---------------------------------------------------------------------------
# 2. Continuous Multi-Turn Deep-Thinking Chat Engine Counterexamples
# ---------------------------------------------------------------------------


class _RecordingMockBackend:
    """Deterministic backend that records every outbound payload and sampling profile."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        sampling: SamplingProfile,
        prefill_prefix: str = "",
    ) -> str:
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "sampling": sampling,
                "prefill_prefix": prefill_prefix,
            }
        )
        return self._responses.pop(0) if self._responses else "پاسخ پیش‌فرض فارسی."


def test_chat_engine_strips_historical_think_and_persists_separately(tmp_path: Path) -> None:
    """Counterexample: Turn 1's `<think>` must be saved for UI, but NEVER resent on Turn 2!"""
    backend = _RecordingMockBackend(
        [
            "<think>\nتحلیل بسیار مفصل نوبت اول: x + (x + 100) = 110 پس x = 5.\n</think>\n\nقیمت توپ ۵ هزار تومان است.",
            "اگر قیمت توپ دو برابر شود (۱۰ هزار تومان)، مجموع جدید ۱۱۵ هزار تومان خواهد شد.",
        ]
    )
    store = SessionStore(tmp_path / "sessions")
    engine = AAIPChatEngine(backend, store=store)
    session = ChatSession()

    r1 = engine.reply(session, "چرا قیمت توپ ۵ هزار تومان می‌شود؟ گام‌به‌گام حساب کن.")
    assert r1.thinking_mode_used is True
    assert r1.thinking is not None and "x + (x + 100) = 110" in r1.thinking
    assert r1.answer == "قیمت توپ ۵ هزار تومان است."
    assert backend.calls[0]["sampling"].do_sample is True  # Never greedy in thinking mode!
    assert backend.calls[0]["sampling"].temperature == 0.6

    r2 = engine.reply(session, "ممنون! اگر دو برابر شود مجموع چقدر است؟ /مستقیم")
    assert r2.thinking_mode_used is False
    assert r2.thinking is None

    # Critical assertion: Turn 2 outbound prompt MUST NOT contain Turn 1's `<think>`!
    turn2_payload = backend.calls[1]["messages"]
    hist_assistant_msg = turn2_payload[2]["content"]
    assert hist_assistant_msg == "قیمت توپ ۵ هزار تومان است."
    assert "<think>" not in hist_assistant_msg
    assert "تحلیل بسیار مفصل نوبت اول" not in hist_assistant_msg

    # Critical assertion: Persisted session on disk STILL retains Turn 1's `<think>` for UI!
    reloaded = store.load(session.session_id)
    assert len(reloaded.turns) == 2
    assert reloaded.turns[0].assistant_thinking is not None
    assert "x + (x + 100) = 110" in reloaded.turns[0].assistant_thinking
    assert reloaded.turns[0].assistant_answer == "قیمت توپ ۵ هزار تومان است."


def test_chat_engine_rolling_summary_bounds_long_continuous_conversation() -> None:
    """Counterexample: 8 long turns under tight context window must trigger rolling summary, never overflow."""
    responses = [f"پاسخ فارسی کامل برای نوبت شماره {i} با جزئیات کافی." for i in range(1, 9)]
    backend = _RecordingMockBackend(responses)
    cfg = ChatEngineConfig(
        max_context_tokens=320,
        summary_trigger_ratio=0.65,
        recent_turns_to_keep=2,
    )
    engine = AAIPChatEngine(backend, config=cfg)
    session = ChatSession(default_mode="direct")

    summarized_seen = False
    for i in range(1, 9):
        res = engine.reply(
            session,
            f"در نوبت {i} درباره پروژه AAIP و معماری RAG فارسی و جستجوی چندموتوره توضیح بده.",
        )
        assert res.estimated_prompt_tokens <= cfg.max_context_tokens
        if res.context_was_summarized:
            summarized_seen = True

    assert summarized_seen is True
    assert session.memory_summary != ""
    assert session.summarized_up_to_turn >= 2
    # Latest turn outbound system message includes the rolling Persian summary
    last_sys = backend.calls[-1]["messages"][0]["content"]
    assert "خلاصه نوبت‌های قبلی" in last_sys


def test_mode_directives_prefill_and_truncated_think_graceful_handling() -> None:
    # Last directive wins if user writes conflicting directives
    cleaned, mode = parse_mode_directive("این سوال را بررسی کن /think نه سریع بگو /no_think")
    assert mode == "direct"
    assert "/think" not in cleaned and "/no_think" not in cleaned

    cleaned_fa, mode_fa = parse_mode_directive("/فکر تفاوت RAM و SSD چیست؟")
    assert mode_fa == "think"
    assert cleaned_fa == "تفاوت RAM و SSD چیست؟"

    # Counterexample: Multi-line Python code with `/think` MUST preserve newlines & indentation!
    multiline_code = "این کد پایتون را بررسی کن:\n```python\ndef add(a, b):\n    return a + b\n```\n/think"
    cleaned_code, mode_code = parse_mode_directive(multiline_code)
    assert mode_code == "think"
    assert "\ndef add(a, b):\n    return a + b\n" in cleaned_code

    assert should_deep_think("سلام!", mode="auto") is False
    assert should_deep_think("چرا عدد ۲ تنها عدد اول زوج است؟", mode="auto") is True

    # Counterexample: Model hits max_new_tokens BEFORE emitting `</think>` with prefill active
    thinking, answer, truncated = parse_model_output(
        "۱. بررسی فرض اول...\n۲. در حال محاسبه معادله اما به سقف توکن رسیدیم",
        prefilled_think=True,
    )
    assert truncated is True
    assert thinking is not None and "بررسی فرض اول" in thinking
    assert "ناتمام" in answer

    # Counterexample: Inline code mentions `</think>` inside real thinking block
    t2, a2, trunc2 = parse_model_output(
        "باید مراقب تگ `</think>` در کد باشیم.\n</think>\n\nپاسخ نهایی تمیز است.",
        prefilled_think=True,
    )
    assert trunc2 is False
    assert t2 == "باید مراقب تگ `</think>` در کد باشیم."
    assert a2 == "پاسخ نهایی تمیز است."


def test_session_store_blocks_path_traversal(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    with pytest.raises(ValueError, match="Invalid session_id"):
        store.load("../../etc/passwd")


def test_evaluator_catches_english_thinking_on_persian_analytical_prompt() -> None:
    """Counterexample: Persian final answer with English <think> MUST fail thinking_persian_ok."""
    bench = load_benchmark(REPO_ROOT / "eval" / "phase1_persian_thinking_benchmark.jsonl")
    think_item = next(x for x in bench if x["id"] == "think-01")
    mixed = (
        "<think>\nLet x be the ball price. Then x + (x + 100) = 110 so 2x = 10 and x = 5.\n</think>\n\n"
        "قیمت توپ ۵ هزار تومان است."
    )
    scored = score_response(think_item, mixed)
    assert scored["persian_ok"] is True
    assert scored["thinking_persian_ok"] is False
    assert scored["structural_pass"] is False
