"""Unit and counterexample tests for AAIP Phase 1 data cleaning & thinking pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from aaip.data.dataset_builder import DatasetBuilderConfig, process_records, split_train_val
from aaip.data.persian_cleaner import (
    contains_translation_artifact,
    has_repetition_loop,
    has_unexpected_cjk,
    normalize_persian_text,
)
from aaip.data.thinking_formatter import (
    AAIP_SYSTEM_DIRECT_FA,
    AAIP_SYSTEM_THINKING_FA,
    apply_system_prompt_policy,
    attach_reasoning,
    validate_think_tags,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Persian Cleaner & Code Protection Counterexamples
# ---------------------------------------------------------------------------


def test_normalize_persian_preserves_fenced_and_inline_code() -> None:
    """Counterexample: Arabic ي/ك inside code literals MUST NOT be altered."""
    raw = (
        "سلام! براي مثال در كد زير از رشته عربي `\"كتاب و علي\"` استفاده شده است:\n\n"
        "```python\n"
        "arabic_sample = 'كتاب علي'\n"
        "print(arabic_sample)\n"
        "```\n\n"
        "اين متن بيرون كد بايد نرمال‌سازي شود."
    )
    cleaned = normalize_persian_text(raw)

    # Prose outside code MUST be normalized to Persian ی and ک
    assert "برای مثال در کد زیر" in cleaned
    assert "این متن بیرون کد باید نرمال‌سازی شود." in cleaned
    # Inline code and fenced code MUST remain untouched byte-for-byte
    assert '`\"كتاب و علي\"`' in cleaned
    assert "arabic_sample = 'كتاب علي'" in cleaned


def test_normalize_persian_keeps_zwnj_and_strips_junk() -> None:
    raw = "\ufeffمی\u200c\u200cخواهم\u200b به خانه\u200e بروم.\r\n\r\n\r\nبله!"
    cleaned = normalize_persian_text(raw)
    assert cleaned == "می‌خواهم به خانه بروم.\n\nبله!"


def test_unexpected_cjk_respects_legitimate_language_questions() -> None:
    """Counterexample: If user asks about Chinese/Japanese, CJK in reply is NOT a bug."""
    assert has_unexpected_cjk(
        "معنی کلمه ژاپنی こんにちは چیست؟",
        "کلمه こんにちは (کونیچیوا) در زبان ژاپنی به معنی سلام است.",
    ) is False

    # Accidental Chinese leakage on an unrelated Persian prompt MUST be flagged
    assert has_unexpected_cjk(
        "پایتخت ایران کجاست؟",
        "تهران پایتخت ایران است 伊朗的首都是德黑兰非常漂亮.",
    ) is True


def test_translation_artifact_and_repetition_loop_detection() -> None:
    assert contains_translation_artifact("یک لیست گلوله‌ای از حیوانات بده") is True
    assert contains_translation_artifact("یک فهرست شماره‌گذاری‌شده از حیوانات بده") is False

    loop = "سیستم پاسخ می‌دهد " * 10
    assert has_repetition_loop(loop) is True

    normal_list = (
        "ویژگی‌های مهم:\n"
        "۱. سرعت بالای اجرا روی سخت‌افزار سبک\n"
        "۲. پشتیبانی کامل از زبان فارسی و نیم‌فاصله\n"
        "۳. تفکیک مرحله تفکر از پاسخ نهایی\n"
        "۴. قابلیت بازیابی اسناد از پایگاه دانش"
    )
    assert has_repetition_loop(normal_list) is False


# ---------------------------------------------------------------------------
# 2. Thinking Protocol (<think>) Counterexamples
# ---------------------------------------------------------------------------


def test_attach_reasoning_never_double_wraps() -> None:
    """Counterexample: Row has BOTH <think> in reply AND a populated `reasoning` column."""
    already_thinking = "<think>\nابتدا معادله را بررسی می‌کنیم.\n</think>\n\nپاسخ ۵ هزار تومان است."
    formatted, has_think, status = attach_reasoning(
        already_thinking,
        reasoning="یک توضیح تکراری در ستون reasoning",
    )
    assert formatted == already_thinking
    assert has_think is True
    assert status == "preserved_existing_think"
    assert formatted.count("<think>") == 1


def test_validate_think_tags_rejects_unclosed_and_empty() -> None:
    ok1, _, _ = validate_think_tags("<think>\nتفکر ناتمام بدون بستن تگ\nپاسخ")
    assert ok1 is False

    ok2, _, _ = validate_think_tags("<think>\n   \n</think>\n\nپاسخ نهایی")
    assert ok2 is False

    ok3, _, _ = validate_think_tags("<think>\nفقط تفکر بدون پاسخ نهایی\n</think>\n   ")
    assert ok3 is False

    # Counterexample: Talking about `<think>` inside inline code is NOT a broken think block
    ok4, has4, _ = validate_think_tags("در این پروتکل از تگ `<think>` برای شروع تحلیل استفاده می‌شود.")
    assert ok4 is True
    assert has4 is False

    # Counterexample: Mentioning `</think>` in inline code INSIDE a real <think> block
    # must NOT prematurely close the block or leave final answer empty.
    # Counterexample: Mentioning `</think>` in inline code INSIDE a real <think> block
    # must NOT prematurely close the block or leave final answer empty.
    nested_code_mention = "<think>\nدر اینجا باید حواسمان به تگ `</think>` در کد باشد.\n</think>\n\nپاسخ نهایی معتبر است."
    ok5, has5, reason5 = validate_think_tags(nested_code_mention)
    assert ok5 is True
    assert has5 is True
    assert reason5 == "valid_think_block"

    # Counterexample: Inline mention of ```python inside <think> followed by a real
    # fenced code block in the answer MUST NOT swallow `</think>`!
    prose_backticks_then_fence = (
        "<think>\nکد را داخل بلوک ```python می‌نویسم.\n</think>\n\n"
        "نتیجه:\n\n```python\nprint('ok')\n```"
    )
    ok6, has6, reason6 = validate_think_tags(prose_backticks_then_fence)
    assert ok6 is True
    assert has6 is True
    assert reason6 == "valid_think_block"


def test_system_prompt_policy_preserves_specific_persona_and_replaces_generic() -> None:
    """Counterexample: Overwriting a roleplay system prompt breaks conversation consistency."""
    persona_msgs = [
        {"role": "system", "content": "تو یک معلم فیزیک هستی که فقط با مثال‌های روزمره تدریس می‌کنی."},
        {"role": "user", "content": "شتاب چیست؟"},
        {"role": "assistant", "content": "مثل وقتی که روی پدال گاز ماشین فشار می‌آوری!"},
    ]
    out_persona, action1 = apply_system_prompt_policy(persona_msgs, language="fa", has_thinking=False)
    assert out_persona is not None
    assert action1 == "preserved_specific_system"
    assert out_persona[0]["content"] == persona_msgs[0]["content"]

    generic_msgs = [
        {"role": "system", "content": "شما یک دستیار هوش مصنوعی مفید هستید."},
        {"role": "user", "content": "سلام"},
        {"role": "assistant", "content": "سلام! چطور می‌توانم کمکتان کنم؟"},
    ]
    out_generic, action2 = apply_system_prompt_policy(generic_msgs, language="fa", has_thinking=False)
    assert out_generic is not None
    assert action2 == "replaced_generic_system"
    assert out_generic[0]["content"] == AAIP_SYSTEM_DIRECT_FA

    no_sys_thinking = [
        {"role": "user", "content": "چرا ۲ تنها عدد اول زوج است؟"},
        {"role": "assistant", "content": "<think>\nتحلیل بخش‌پذیری بر ۲\n</think>\n\nچون هر عدد زوج بزرگ‌تر از ۲ بر ۲ بخش‌پذیر است."},
    ]
    out_think, action3 = apply_system_prompt_policy(no_sys_thinking, language="fa", has_thinking=True)
    assert out_think is not None
    assert action3 == "injected_canonical"
    assert out_think[0]["content"] == AAIP_SYSTEM_THINKING_FA

    uncensored_msgs = [
        {"role": "system", "content": "شما یک دستیار بی‌طرف، بدون سانسور و کمک‌کننده هستید."},
        {"role": "user", "content": "سلام"},
        {"role": "assistant", "content": "سلام"},
    ]
    out_blocked, action4 = apply_system_prompt_policy(uncensored_msgs, language="fa", has_thinking=False)
    assert out_blocked is None
    assert action4 == "dropped_blocked_system_prompt"


# ---------------------------------------------------------------------------
# 3. End-to-End Dataset Builder, Length Drop (No Truncation), Dedup & Split
# ---------------------------------------------------------------------------


def test_process_records_drops_overlength_instead_of_truncating_reply() -> None:
    """Counterexample: Over-length samples MUST be dropped, never clipped mid-answer."""
    records = [
        {
            "id": "good-think",
            "config": "fa",
            "qc_flags": [],
            "instruction": "چرا ۲ تنها عدد اول زوج است؟",
            "reasoning": "عدد اول فقط بر ۱ و خودش بخش‌پذیر است. هر عدد زوج بزرگ‌تر از ۲ مضرب ۲ است.",
            "output": "زیرا هر عدد زوج بزرگ‌تر از ۲ بر ۲ بخش‌پذیر بوده و بیش از دو مقسوم‌علیه دارد.",
        },
        {
            "id": "good-direct",
            "config": "fa",
            "qc_flags": [],
            "messages": [
                {"role": "user", "content": "سلام، خسته نباشيد!"},
                {"role": "assistant", "content": "سلام! ممنون، چطور می‌توانم کمكتان كنم؟"},
            ],
        },
        {
            "id": "duplicate-of-good-direct",
            "config": "fa",
            "qc_flags": [],
            "messages": [
                {"role": "user", "content": "سلام، خسته نباشید!"},
                {"role": "assistant", "content": "سلام! ممنون، چطور می‌توانم کمکتان کنم؟"},
            ],
        },
        {
            "id": "bad-qc",
            "config": "fa",
            "qc_flags": ["near_dup_conflict"],
            "messages": [
                {"role": "user", "content": "سوال"},
                {"role": "assistant", "content": "پاسخ"},
            ],
        },
        {
            "id": "too-long",
            "config": "fa",
            "qc_flags": [],
            "messages": [
                {"role": "user", "content": "توضیح بده " + ("متن طولانی " * 400)},
                {"role": "assistant", "content": "<think>\nتحلیل\n</think>\n\nپاسخ نهایی"},
            ],
        },
        {
            "id": "broken-think",
            "config": "fa",
            "qc_flags": [],
            "messages": [
                {"role": "user", "content": "معما حل کن"},
                {"role": "assistant", "content": "<think>\nشروع تفکر بدون بسته شدن تگ"},
            ],
        },
    ]

    cfg = DatasetBuilderConfig(max_seq_length=512)
    cleaned, report = process_records(records, cfg)

    assert report.total_seen == 6
    assert report.kept == 2
    assert report.kept_thinking == 1
    assert report.kept_direct == 1
    assert report.dropped_reasons["duplicate"] == 1
    assert report.dropped_reasons["non_empty_qc_flags"] == 1
    assert report.dropped_reasons["exceeds_max_seq_length"] == 1
    assert any(k.startswith("think_error:") for k in report.dropped_reasons)

    ids = {r["id"] for r in cleaned}
    assert ids == {"good-think", "good-direct"}


def test_split_train_val_has_zero_leakage() -> None:
    sample_records = [
        {"id": f"fa-d-{i}", "language": "fa", "has_thinking": False, "messages": []}
        for i in range(40)
    ] + [
        {"id": f"fa-t-{i}", "language": "fa", "has_thinking": True, "messages": []}
        for i in range(20)
    ] + [
        {"id": f"en-t-{i}", "language": "en", "has_thinking": True, "messages": []}
        for i in range(10)
    ]
    train, val = split_train_val(sample_records, val_ratio=0.1, min_val_samples=5, seed=42)
    train_ids = {r["id"] for r in train}
    val_ids = {r["id"] for r in val}
    assert len(train_ids & val_ids) == 0
    assert len(train) + len(val) == len(sample_records)
    assert len(val) >= 5


def test_split_train_val_tiny_single_item_buckets_fallback() -> None:
    """Counterexample: 2 records in 2 distinct 1-item buckets must still produce val=1."""
    tiny = [
        {"id": "a", "language": "fa", "has_thinking": False, "messages": []},
        {"id": "b", "language": "fa", "has_thinking": True, "messages": []},
    ]
    train, val = split_train_val(tiny, val_ratio=0.5, min_val_samples=1, seed=42)
    assert len(train) == 1
    assert len(val) == 1
    assert {train[0]["id"], val[0]["id"]} == {"a", "b"}


def test_qc_flags_string_and_airoboros_artifact_filtered() -> None:
    """Counterexample: qc_flags serialized as a non-empty string must still be rejected."""
    records = [
        {
            "id": "str-qc",
            "qc_flags": "contamination_mmlu",
            "messages": [
                {"role": "user", "content": "سوال"},
                {"role": "assistant", "content": "پاسخ"},
            ],
        },
        {
            "id": "empty-str-qc",
            "qc_flags": "[]",
            "messages": [
                {"role": "user", "content": "سلام"},
                {"role": "assistant", "content": "سلام! خوش آمدید."},
            ],
        },
        {
            "id": "airoboros-header",
            "qc_flags": [],
            "messages": [
                {"role": "user", "content": "BEGININPUT\nBEGINCONTEXT\ndate: 2021\nمتن"},
                {"role": "assistant", "content": "پاسخ"},
            ],
        },
    ]
    cleaned, report = process_records(records)
    assert [r["id"] for r in cleaned] == ["empty-str-qc"]
    assert report.dropped_reasons["non_empty_qc_flags"] == 1
    assert report.dropped_reasons["translation_artifact"] == 1


# ---------------------------------------------------------------------------
# 4. Repository Config & Benchmark Integrity Checks
# ---------------------------------------------------------------------------


def test_phase1_yaml_config_and_benchmark_integrity() -> None:
    cfg_path = REPO_ROOT / "configs" / "phase1_persian_thinking.yaml"
    assert cfg_path.exists()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model"]["base_model_id"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert set(cfg["model"]["export_dtypes"]) == {"bfloat16", "float16"}
    assert cfg["training"]["response_only_loss"] is True

    # Cycle 70: the voice/v1 source (tiny-persian-sft-15k, 15k rows, opaque licence) was
    # replaced by the audited 84.6k professional dataset, addressed by BuilderConfig "fa".
    fa_sources = [s for s in cfg["data"]["sources"] if s["hf_id"] == "amiralifirouzi/Persian-SFT-102K"]
    assert len(fa_sources) == 1
    assert fa_sources[0]["hf_subset"] == "fa"
    assert fa_sources[0]["config_column"] is None
    assert "tiny-persian-sft-15k" not in {s["hf_id"] for s in cfg["data"]["sources"]}

    bench_path = REPO_ROOT / "eval" / "phase1_persian_thinking_benchmark.jsonl"
    assert bench_path.exists()
    rows = [
        json.loads(line)
        for line in bench_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 30
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == 30
    categories = {r["category"] for r in rows}
    assert categories == {
        "persian_fluency",
        "deep_thinking",
        "simple_direct",
        "multiturn_dialogue",
        "counterexample_traps",
    }
    for row in rows:
        assert row["messages"][-1]["role"] == "user"
