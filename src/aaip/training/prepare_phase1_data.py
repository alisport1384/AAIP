"""CLI to build cleaned Phase 1 Persian Fluency & Deep-Thinking train/val JSONL datasets.

Usage:
    # Full dataset build from Hugging Face (for Colab / Kaggle / GPU runs)
    python -m aaip.training.prepare_phase1_data \
        --config configs/phase1_persian_thinking.yaml \
        --output-dir data/processed/phase1

    # Offline smoke test (zero downloads; verifies end-to-end pipeline locally)
    python -m aaip.training.prepare_phase1_data \
        --config configs/phase1_persian_thinking.yaml \
        --output-dir data/processed/phase1_smoke \
        --smoke-test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from aaip.data.dataset_builder import (
    DatasetBuilderConfig,
    load_hf_source,
    process_records,
    save_jsonl,
    split_train_val,
)
from aaip.data.thinking_booster import (
    ThinkingBoostConfig,
    boost_and_balance_phase1_records,
    is_authentic_persian_thinking,
    load_seed_records,
    strip_historical_think_blocks,
)


def build_smoke_test_records() -> list[dict[str, Any]]:
    """Curated Persian + Deep-Thinking + Multi-turn synthetic records for offline smoke tests."""
    return [
        {
            "id": "smoke-fa-1",
            "source": "aaip-smoke",
            "config": "fa",
            "language": "fa",
            "qc_flags": [],
            "messages": [
                {"role": "user", "content": "سلام! حالت چطوره؟"},
                {"role": "assistant", "content": "سلام! ممنون، خیلی خوبم. چطور می‌توانم امروز کمکتان کنم؟"},
            ],
        },
        {
            "id": "smoke-fa-2",
            "source": "aaip-smoke",
            "config": "fa",
            "language": "fa",
            "qc_flags": [],
            "messages": [
                {"role": "user", "content": "پایتخت ایران کجاست؟"},
                {"role": "assistant", "content": "پایتخت کشور ایران شهر تهران است."},
            ],
        },
        {
            "id": "smoke-think-1",
            "source": "aaip-smoke",
            "config": "fa",
            "language": "fa",
            "qc_flags": [],
            "instruction": "یک چوب و یک توپ با هم ۱۱۰ هزار تومان قیمت دارند. قیمت چوب ۱۰۰ هزار تومان بیشتر از توپ است. قیمت توپ چقدر است؟",
            "reasoning": "فرض می‌کنیم قیمت توپ x باشد. پس قیمت چوب x + 100 است. مجموع آن‌ها x + (x + 100) = 110 می‌شود. بنابراین 2x = 10 و x = 5 هزار تومان است. اگر کسی بگوید ۱۰ هزار تومان، آن‌وقت چوب ۱۱۰ هزار تومان می‌شود و مجموع ۱۲۰ می‌شود که نادرست است.",
            "output": "قیمت توپ ۵ هزار تومان است (و قیمت چوب ۱۰۵ هزار تومان که با هم ۱۱۰ هزار تومان می‌شوند).",
        },
        {
            "id": "smoke-think-2",
            "source": "aaip-smoke",
            "config": "fa",
            "language": "fa",
            "qc_flags": [],
            "messages": [
                {
                    "role": "user",
                    "content": "آیا ادعای «هر عدد اولی فرد است» درست است؟ با مثال نقض توضیح بده.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "تعریف عدد اول: عددی طبیعی بزرگ‌تر از ۱ که فقط بر ۱ و خودش بخش‌پذیر است.\n"
                        "عدد ۲ فقط بر ۱ و ۲ بخش‌پذیر است، پس اول است و هم‌زمان زوج است.\n"
                        "بنابراین عدد ۲ مثال نقض قطعی برای این ادعا است.\n"
                        "</think>\n\n"
                        "خیر، این ادعا نادرست است. مثال نقض آن عدد **۲** است که هم زوج است و هم اول (تنها عدد اول زوج)."
                    ),
                },
            ],
        },
        {
            "id": "smoke-think-3",
            "source": "aaip-smoke",
            "config": "fa",
            "language": "fa",
            "qc_flags": [],
            "messages": [
                {
                    "role": "user",
                    "content": "یک کالا ۲۰ درصد گران و سپس ۲۰ درصد ارزان شد. آیا به قیمت اول برمی‌گردد؟",
                },
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "فرض کنیم قیمت اولیه ۱۰۰ تومان باشد.\n"
                        "پس از ۲۰ درصد افزایش: ۱۰۰ × ۱.۲ = ۱۲۰ تومان.\n"
                        "پس از ۲۰ درصد کاهش نسبت به ۱۲۰: ۱۲۰ × ۰.۸ = ۹۶ تومان.\n"
                        "مقایسه ۹۶ با ۱۰۰ نشان می‌دهد ۴ درصد کاهش خالص داشته‌ایم.\n"
                        "</think>\n\n"
                        "خیر، قیمت نهایی به قیمت اولیه برنمی‌گردد و **۴ درصد کمتر** از قیمت اولیه خواهد بود."
                    ),
                },
            ],
        },
        {
            "id": "smoke-multi-1",
            "source": "aaip-smoke",
            "config": "fa",
            "language": "fa",
            "qc_flags": [],
            "messages": [
                {"role": "user", "content": "سه شهر تاریخی ایران را نام ببر."},
                {"role": "assistant", "content": "اصفهان، شیراز و یزد سه نمونه از شهرهای تاریخی برجسته ایران هستند."},
                {"role": "user", "content": "درباره سومی که گفتی یک نکته کوتاه بگو."},
                {"role": "assistant", "content": "یزد به خاطر بافت تاریخی خشتی، بادگیرهای منحصربه‌فرد و ثبت در میراث جهانی یونسکو مشهور است."},
            ],
        },
        {
            "id": "smoke-multi-2",
            "source": "aaip-smoke",
            "config": "fa",
            "language": "fa",
            "qc_flags": [],
            "messages": [
                {"role": "user", "content": "می‌خواهم با پایتون API سریع بسازم."},
                {"role": "assistant", "content": "FastAPI انتخابی عالی برای ساخت API سریع و غیرهمزمان در پایتون است."},
                {"role": "user", "content": "کد ساده‌اش را بنویس."},
                {
                    "role": "assistant",
                    "content": (
                        "نمونه کد ساده با FastAPI:\n\n"
                        "```python\n"
                        "from fastapi import FastAPI\n\n"
                        "app = FastAPI()\n\n"
                        "@app.get('/ping')\n"
                        "def ping():\n"
                        "    return {'status': 'ok'}\n"
                        "```"
                    ),
                },
            ],
        },
        {
            "id": "smoke-en-replay-1",
            "source": "aaip-smoke-replay",
            "config": "fa_replay",
            "language": "en",
            "qc_flags": [],
            "messages": [
                {"role": "user", "content": "If 5 machines take 5 minutes to make 5 widgets, how long do 100 machines take to make 100 widgets?"},
                {
                    "role": "assistant",
                    "content": (
                        "<think>\n"
                        "Each machine makes 1 widget in 5 minutes independently.\n"
                        "So 100 machines working in parallel make 100 widgets in 5 minutes.\n"
                        "</think>\n\n"
                        "It takes 5 minutes."
                    ),
                },
            ],
        },
    ]


def config_from_yaml(yaml_cfg: dict[str, Any]) -> DatasetBuilderConfig:
    cleaning = yaml_cfg.get("data", {}).get("cleaning", {})
    split_cfg = yaml_cfg.get("data", {}).get("split", {})
    return DatasetBuilderConfig(
        normalize_persian=bool(cleaning.get("normalize_persian", True)),
        drop_non_empty_qc_flags=bool(cleaning.get("drop_non_empty_qc_flags", True)),
        drop_translation_artifacts=bool(cleaning.get("drop_translation_artifacts", True)),
        drop_repetition_loops=bool(cleaning.get("drop_repetition_loops", True)),
        drop_unexpected_cjk=bool(cleaning.get("drop_unexpected_cjk", True)),
        drop_uncensored_system_prompts=bool(cleaning.get("drop_uncensored_system_prompts", True)),
        min_assistant_chars=int(cleaning.get("min_assistant_chars", 2)),
        max_seq_length=int(cleaning.get("max_seq_length", 2048)),
        fallback_chars_per_token_fa=float(cleaning.get("fallback_chars_per_token_fa", 2.2)),
        fallback_chars_per_token_en=float(cleaning.get("fallback_chars_per_token_en", 3.8)),
        deduplicate=bool(cleaning.get("deduplicate", True)),
        val_ratio=float(split_cfg.get("val_ratio", 0.05)),
        min_val_samples=int(split_cfg.get("min_val_samples", 50)),
        max_val_samples=int(split_cfg.get("max_val_samples", 500)),
        seed=int(split_cfg.get("seed", 42)),
    )


def boost_config_from_yaml(yaml_cfg: dict[str, Any]) -> tuple[bool, str | None, ThinkingBoostConfig]:
    tb = yaml_cfg.get("data", {}).get("thinking_boost", {})
    enabled = bool(tb.get("enabled", True))
    seed_file = tb.get("seed_file")
    cfg = ThinkingBoostConfig(
        min_persian_ratio_in_think=float(tb.get("min_persian_ratio_in_think", 0.65)),
        target_fa_think_ratio=float(tb.get("target_fa_think_ratio", 0.28)),
        max_fa_think_oversample=int(tb.get("max_fa_think_oversample", 3)),
        max_en_replay_ratio=float(tb.get("max_en_replay_ratio", 0.20)),
        max_en_think_share_of_replay=float(tb.get("max_en_think_share_of_replay", 0.30)),
        strip_historical_turn_thinking=bool(tb.get("strip_historical_turn_thinking", True)),
        seed_repeat=int(tb.get("seed_repeat", 2)),
        seed=int(yaml_cfg.get("project", {}).get("seed", 42)),
    )
    return enabled, seed_file, cfg


def build_phase1_dataset(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    smoke_test: bool = False,
    max_samples_per_source: int | None = None,
    use_hf_tokenizer: bool = False,
    enable_thinking_boost: bool | None = None,
) -> dict[str, Any]:
    """Execute full Phase 1 data preparation with leak-free train-only thinking boost.

    Strict anti-leakage order:
    1. Clean & deduplicate raw dataset pool.
    2. Strip historical turn `<think>` and reject English-thinking masquerading as Persian.
    3. Split unique records into `train` and `val` FIRST (zero overlap guaranteed!).
    4. Apply thinking-ratio balancing & curated Persian gold seeds ONLY to `train`.
    """
    cfg_path = Path(config_path).resolve()
    repo_root = cfg_path.parent.parent
    yaml_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    builder_cfg = config_from_yaml(yaml_cfg)
    yaml_boost_enabled, seed_file_rel, boost_cfg = boost_config_from_yaml(yaml_cfg)
    do_boost = yaml_boost_enabled if enable_thinking_boost is None else enable_thinking_boost
    seed = int(yaml_cfg.get("project", {}).get("seed", 42))

    raw_records: list[dict[str, Any]] = []
    if smoke_test:
        raw_records = build_smoke_test_records()
        builder_cfg.min_val_samples = 2
        builder_cfg.val_ratio = 0.25
    else:
        for src in yaml_cfg.get("data", {}).get("sources", []):
            if not src.get("enabled", True):
                continue
            src_copy = dict(src)
            if max_samples_per_source is not None:
                orig_max = src_copy.get("max_samples")
                src_copy["max_samples"] = (
                    min(orig_max, max_samples_per_source)
                    if orig_max
                    else max_samples_per_source
                )
            rows = load_hf_source(src_copy, seed=seed)
            src_lang = src_copy.get("language", "fa")
            for row in rows:
                row.setdefault("language", src_lang)
                row.setdefault("source", src_copy.get("name", src_copy["hf_id"]))
            raw_records.extend(rows)

    token_counter = None
    if use_hf_tokenizer:
        from transformers import AutoTokenizer

        from aaip.training.loss_masking import render_qwen_chatml_with_spans

        base_id = yaml_cfg["model"]["base_model_id"]
        tokenizer = AutoTokenizer.from_pretrained(base_id, use_fast=True)

        def _exact_counter(msgs: list[dict[str, str]]) -> int:
            text, _ = render_qwen_chatml_with_spans(msgs)
            return len(tokenizer(text, add_special_tokens=False)["input_ids"])

        token_counter = _exact_counter

    cleaned, report = process_records(
        raw_records,
        builder_cfg,
        token_counter=token_counter,
    )

    # Pre-split purity pass (NO oversampling yet!):
    # strip historical `<think>` and reject fake-Persian (English) `<think>` traces.
    purified_pool: list[dict[str, Any]] = []
    pre_split_dropped_en_think = 0
    for rec in cleaned:
        msgs = rec["messages"]
        if boost_cfg.strip_historical_turn_thinking:
            msgs, _ = strip_historical_think_blocks(msgs)
            rec["messages"] = msgs
        if rec.get("language") == "fa" and rec.get("has_thinking"):
            ok_fa, _ = is_authentic_persian_thinking(
                msgs[-1]["content"],
                min_persian_ratio=boost_cfg.min_persian_ratio_in_think,
            )
            if not ok_fa:
                pre_split_dropped_en_think += 1
                continue
        purified_pool.append(rec)

    # Split unique deduplicated pool FIRST so val.jsonl is 100% pure and leak-free!
    train_rows, val_rows = split_train_val(
        purified_pool,
        val_ratio=builder_cfg.val_ratio,
        min_val_samples=builder_cfg.min_val_samples,
        max_val_samples=builder_cfg.max_val_samples,
        seed=builder_cfg.seed,
    )

    boost_stats: dict[str, Any] = {"enabled": False}
    if do_boost and not smoke_test:
        cleaned_seeds: list[dict[str, Any]] = []
        if seed_file_rel:
            seed_path = Path(seed_file_rel)
            if not seed_path.is_absolute():
                seed_path = repo_root / seed_path
            if seed_path.exists():
                raw_seeds = load_seed_records(seed_path)
                cleaned_seeds, _ = process_records(
                    raw_seeds,
                    builder_cfg,
                    token_counter=token_counter,
                )
        train_rows, boost_stats = boost_and_balance_phase1_records(
            train_rows,
            boost_cfg,
            seed_records=cleaned_seeds,
        )
        boost_stats["enabled"] = True

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.jsonl"
    val_path = out / "val.jsonl"
    report_path = out / "build_report.json"

    n_train = save_jsonl(train_rows, train_path)
    n_val = save_jsonl(val_rows, val_path)

    summary = {
        "smoke_test": smoke_test,
        "train_path": str(train_path),
        "val_path": str(val_path),
        "num_train": n_train,
        "num_val": n_val,
        "pre_split_dropped_english_in_fa_think": pre_split_dropped_en_think,
        "audit_report": report.to_dict(),
        "thinking_boost_stats": boost_stats,
    }
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare AAIP Phase 1 Persian + Thinking dataset.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase1_persian_thinking.yaml",
        help="Path to Phase 1 YAML configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed/phase1",
        help="Directory to write train.jsonl, val.jsonl, and build_report.json.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Generate a tiny offline synthetic Persian/thinking dataset with zero HF downloads.",
    )
    parser.add_argument(
        "--max-samples-per-source",
        type=int,
        default=None,
        help="Optional cap per enabled Hugging Face source for quick experiments.",
    )
    parser.add_argument(
        "--use-hf-tokenizer",
        action="store_true",
        help="Count exact Qwen2.5 token lengths using AutoTokenizer during filtering.",
    )
    parser.add_argument(
        "--no-thinking-boost",
        action="store_true",
        help="Disable Persian thinking-ratio balancing and gold seed injection.",
    )
    args = parser.parse_args()

    summary = build_phase1_dataset(
        config_path=args.config,
        output_dir=args.output_dir,
        smoke_test=args.smoke_test,
        max_samples_per_source=args.max_samples_per_source,
        use_hf_tokenizer=args.use_hf_tokenizer,
        enable_thinking_boost=(False if args.no_thinking_boost else None),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
