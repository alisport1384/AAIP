"""Automated Phase 1 benchmark evaluator for Persian Fluency & Deep Thinking.

Scores model outputs on the 30-item `eval/phase1_persian_thinking_benchmark.jsonl`
suite across:
1. `<think>...</think>` protocol validity (zero unclosed/empty/malformed tags).
2. Mode appropriateness (deep thinking on analytical/trap prompts; direct concise
   answers on simple greetings).
3. Persian script purity on final answer (ignoring code blocks and digits).
4. Zero accidental CJK leakage, zero repetition-loop collapse, zero translation artifacts.
5. Side-by-side Markdown comparison report between Base `Qwen2.5-0.5B-Instruct`
   and Fine-Tuned `AAIP-v1`.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from aaip.data.persian_cleaner import (
    contains_translation_artifact,
    has_repetition_loop,
    has_unexpected_cjk,
    strip_code_segments,
)
from aaip.data.thinking_formatter import (
    AAIP_SYSTEM_DIRECT_FA,
    AAIP_SYSTEM_THINKING_FA,
    validate_think_tags,
)

_PERSIAN_LETTER_RE = re.compile(r"[\u0621-\u064a\u067e\u0686\u0698\u06a9\u06af\u06cc]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_THINK_EXTRACT_RE = re.compile(r"^\s*<think>([\s\S]*?)</think>([\s\S]*)$")


def load_benchmark(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_think_and_answer(response_text: str) -> tuple[str | None, str]:
    """Split a valid `<think>...</think>` prefix from the final answer."""
    is_valid, has_think, _ = validate_think_tags(response_text)
    if is_valid and has_think:
        # Use index-preserving code masking via validate_think_tags' invariant
        from aaip.data.thinking_formatter import _THINK_TAG_RE, _strip_code_preserving_length

        masked = _strip_code_preserving_length(response_text)
        matches = list(_THINK_TAG_RE.finditer(masked))
        if len(matches) == 2:
            open_m, close_m = matches[0], matches[1]
            return (
                response_text[open_m.end() : close_m.start()].strip(),
                response_text[close_m.end() :].strip(),
            )
    return None, response_text.strip()


def compute_persian_letter_ratio(text: str) -> float:
    """Ratio of Persian letters to (Persian + Latin letters) outside code blocks."""
    prose = strip_code_segments(text)
    fa_count = len(_PERSIAN_LETTER_RE.findall(prose))
    en_count = len(_LATIN_LETTER_RE.findall(prose))
    denom = fa_count + en_count
    if denom == 0:
        return 0.0
    return round(fa_count / denom, 4)


def score_response(item: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Compute deterministic quality metrics for a single benchmark item."""
    user_text = "\n".join(
        m["content"] for m in item["messages"] if m.get("role") == "user"
    )
    expect_thinking = bool(item.get("expect_thinking", False))

    cleaned = (response_text or "").strip()
    non_empty = len(cleaned) >= 2
    tag_valid, has_think, tag_reason = validate_think_tags(cleaned)
    think_body, final_answer = extract_think_and_answer(cleaned)

    if expect_thinking:
        mode_appropriate = tag_valid and has_think
    else:
        # Simple/direct prompts must not produce broken tags and shouldn't over-think
        mode_appropriate = tag_valid and (not has_think)

    no_cjk = not has_unexpected_cjk(user_text, cleaned)
    no_rep = not has_repetition_loop(cleaned)
    no_artifact = not contains_translation_artifact(cleaned)
    fa_ratio = compute_persian_letter_ratio(final_answer)
    persian_ok = fa_ratio >= 0.70

    # Verify Persian deep-thinking purity (prevents English-thinking leakage on Persian prompts)
    think_fa_ratio = compute_persian_letter_ratio(think_body) if think_body else 0.0
    thinking_persian_ok = (think_fa_ratio >= 0.65) if (expect_thinking and has_think) else True

    # Composite structural pass for automated regression gating
    structural_pass = all(
        [
            non_empty,
            tag_valid,
            mode_appropriate,
            no_cjk,
            no_rep,
            no_artifact,
            persian_ok,
            thinking_persian_ok,
        ]
    )

    return {
        "id": item["id"],
        "category": item["category"],
        "expect_thinking": expect_thinking,
        "has_thinking": has_think,
        "tag_valid": tag_valid,
        "tag_reason": tag_reason,
        "mode_appropriate": mode_appropriate,
        "no_unexpected_cjk": no_cjk,
        "no_repetition_loop": no_rep,
        "no_translation_artifact": no_artifact,
        "persian_letter_ratio": fa_ratio,
        "persian_ok": persian_ok,
        "thinking_persian_ratio": think_fa_ratio,
        "thinking_persian_ok": thinking_persian_ok,
        "non_empty": non_empty,
        "structural_pass": structural_pass,
        "think_chars": len(think_body) if think_body else 0,
        "answer_chars": len(final_answer),
        "response": cleaned,
    }


def summarize_scores(scored_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate benchmark scores overall and per category."""
    n = len(scored_items)
    if n == 0:
        return {"count": 0}

    def _rate(key: str, subset: list[dict[str, Any]]) -> float:
        return round(sum(1 for x in subset if x[key]) / len(subset), 4) if subset else 0.0

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored_items:
        by_cat[row["category"]].append(row)

    think_items = [x for x in scored_items if x["expect_thinking"]]
    direct_items = [x for x in scored_items if not x["expect_thinking"]]

    tag_reason_counts: dict[str, int] = defaultdict(int)
    for row in scored_items:
        tag_reason_counts[str(row.get("tag_reason", "unknown"))] += 1

    return {
        "count": n,
        "structural_pass_rate": _rate("structural_pass", scored_items),
        "tag_valid_rate": _rate("tag_valid", scored_items),
        "mode_appropriate_rate": _rate("mode_appropriate", scored_items),
        "thinking_compliance_rate": _rate("mode_appropriate", think_items),
        "thinking_persian_purity_rate": _rate("thinking_persian_ok", think_items),
        "direct_conciseness_rate": _rate("mode_appropriate", direct_items),
        "no_cjk_rate": _rate("no_unexpected_cjk", scored_items),
        "no_repetition_rate": _rate("no_repetition_loop", scored_items),
        "persian_ok_rate": _rate("persian_ok", scored_items),
        "avg_persian_ratio": round(
            sum(x["persian_letter_ratio"] for x in scored_items) / n, 4
        ),
        "tag_reason_counts": dict(sorted(tag_reason_counts.items())),
        "per_category_pass_rate": {
            cat: _rate("structural_pass", rows) for cat, rows in sorted(by_cat.items())
        },
    }


def render_markdown_report(
    summaries: dict[str, dict[str, Any]],
    *,
    title: str = "گزارش ارزیابی فاز ۱ AAIP (فارسی روان + تفکر عمیق)",
) -> str:
    """Render a side-by-side Persian Markdown comparison table for one or more models."""
    model_names = list(summaries.keys())
    lines = [f"# {title}", ""]
    header = "| معیار | " + " | ".join(model_names) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in model_names) + " |"
    lines.extend([header, sep])

    metrics = [
        ("تعداد سناریو", "count", False),
        ("نرخ قبولی ساختاری کل", "structural_pass_rate", True),
        ("سلامت تگ `<think>...</think>`", "tag_valid_rate", True),
        ("تطابق حالت تفکر/مستقیم", "mode_appropriate_rate", True),
        ("تفکر عمیق در سوالات تحلیلی", "thinking_compliance_rate", True),
        ("خلوص فارسی درون بلوک `<think>`", "thinking_persian_purity_rate", True),
        ("پاسخ مستقیم در سوالات ساده", "direct_conciseness_rate", True),
        ("عدم نشت کاراکتر چینی (CJK)", "no_cjk_rate", True),
        ("عدم حلقه تکرار", "no_repetition_rate", True),
        ("خلوص نگارش فارسی (≥۷۰٪)", "persian_ok_rate", True),
        ("میانگین نسبت حروف فارسی", "avg_persian_ratio", True),
    ]

    for label, key, is_pct in metrics:
        vals: list[str] = []
        for name in model_names:
            raw = summaries[name].get(key, 0)
            vals.append(f"{raw * 100:.1f}%" if is_pct else str(raw))
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    return "\n".join(lines) + "\n"


def _build_eval_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    sys_prompt = (
        AAIP_SYSTEM_THINKING_FA if item.get("expect_thinking") else AAIP_SYSTEM_DIRECT_FA
    )
    msgs = list(item["messages"])
    if not msgs or msgs[0].get("role") != "system":
        msgs = [{"role": "system", "content": sys_prompt}, *msgs]
    return msgs


def evaluate_model_live(
    model_path_or_id: str,
    benchmark_items: list[dict[str, Any]],
    *,
    adapter_path: str | None = None,
    max_new_tokens: int = 1024,
    batch_size: int = 8,
    thinking_temperature: float = 0.6,
    thinking_top_p: float = 0.95,
    direct_temperature: float = 0.5,
    direct_top_p: float = 0.85,
    top_k: int = 20,
    repetition_penalty: float = 1.08,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run live batched inference on a Hugging Face model (or base + LoRA adapter) and score.

    Uses left-padded mini-batches grouped by thinking/direct mode so Colab T4 evaluation
    finishes ~5-6x faster (~45s per 30-item benchmark) and prints flushed progress after
    every batch to prevent idle notebook disconnects.
    """
    import time
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from aaip.training.loss_masking import ensure_qwen_pad_token
    from aaip.training.precision import resolve_precision_plan

    t0 = time.monotonic()
    plan = resolve_precision_plan("auto")
    effective_bs = max(1, batch_size if plan.device == "cuda" else 1)

    tokenizer = AutoTokenizer.from_pretrained(model_path_or_id, use_fast=True)
    ensure_qwen_pad_token(tokenizer)
    tokenizer.padding_side = "left"

    tf_major = int(transformers.__version__.split(".", 1)[0])
    dtype_kwarg = "dtype" if tf_major >= 5 else "torch_dtype"
    eval_dtype = (
        torch.bfloat16
        if plan.has_native_bf16
        else (torch.float16 if plan.device == "cuda" else torch.float32)
    )

    label = Path(model_path_or_id).name if Path(model_path_or_id).exists() else model_path_or_id
    print(
        f"[Eval Phase1] Loading {label} on {plan.device} ({eval_dtype}, batch_size={effective_bs})...",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path_or_id,
        **{dtype_kwarg: eval_dtype, "low_cpu_mem_usage": True},
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)

    model.to(plan.device)
    model.eval()

    indexed = list(enumerate(benchmark_items))
    groups = [
        ("direct", [(i, it) for i, it in indexed if not bool(it.get("expect_thinking", False))]),
        ("thinking", [(i, it) for i, it in indexed if bool(it.get("expect_thinking", False))]),
    ]

    scored_by_idx: dict[int, dict[str, Any]] = {}
    done = 0
    total = len(benchmark_items)

    for group_name, group_entries in groups:
        if not group_entries:
            continue
        expect_think = group_name == "thinking"
        temp = thinking_temperature if expect_think else direct_temperature
        top_p = thinking_top_p if expect_think else direct_top_p
        # Persian <think>...</think> + final answer needs >=1024 tokens (~350-450 Persian words)
        # so deep reasoning isn't prematurely truncated before emitting `</think>`.
        item_max_tokens = max(max_new_tokens, 1024) if expect_think else min(max_new_tokens, 512)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": item_max_tokens,
            "repetition_penalty": repetition_penalty,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temp > 0:
            gen_kwargs.update(
                {"do_sample": True, "temperature": temp, "top_p": top_p, "top_k": top_k}
            )
        else:
            gen_kwargs["do_sample"] = False

        for start in range(0, len(group_entries), effective_bs):
            batch = group_entries[start : start + effective_bs]
            prompts = [
                tokenizer.apply_chat_template(
                    _build_eval_messages(it), tokenize=False, add_generation_prompt=True
                )
                for _, it in batch
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(plan.device)
            prompt_len = enc["input_ids"].shape[1]

            with torch.no_grad():
                out = model.generate(**enc, **gen_kwargs)

            for row_pos, (orig_idx, item) in enumerate(batch):
                new_tokens = out[row_pos][prompt_len:]
                reply = tokenizer.decode(new_tokens, skip_special_tokens=True)
                scored_by_idx[orig_idx] = score_response(item, reply)

            done += len(batch)
            print(
                f"[Eval Phase1] {label} | {group_name} | {done}/{total} done ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    scored = [scored_by_idx[i] for i in range(total)]

    # Release VRAM cleanly before loading any second comparison model (prevents Colab T4 OOM)
    import gc

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return scored, summarize_scores(scored)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AAIP Phase 1 Persian & Deep Thinking.")
    parser.add_argument(
        "--benchmark",
        type=str,
        default="eval/phase1_persian_thinking_benchmark.jsonl",
    )
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument(
        "--finetuned-model",
        type=str,
        default=None,
        help="Path to merged fine-tuned model directory (optional).",
    )
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default=None,
        help="Optional LoRA adapter dir to attach onto --base-model instead of --finetuned-model.",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/phase1-eval")
    parser.add_argument("--limit", type=int, default=None, help="Optional item cap for quick check.")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--reuse-base",
        action="store_true",
        help="Reuse cached base model evaluation from output-dir/base_cache.json if matching.",
    )
    args = parser.parse_args()

    items = load_benchmark(args.benchmark)
    if args.limit:
        items = items[: args.limit]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_details: dict[str, Any] = {}
    summaries: dict[str, dict[str, Any]] = {}

    base_cache_path = out_dir / "base_cache.json"
    base_loaded = False
    if args.reuse_base and base_cache_path.exists():
        try:
            cached = json.loads(base_cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("base_model") == args.base_model
                and cached.get("max_new_tokens") == args.max_new_tokens
                and len(cached.get("details", [])) == len(items)
            ):
                base_scored = cached["details"]
                base_summary = cached["summary"]
                base_loaded = True
                print(f"[Eval Phase1] Reusing cached base results from {base_cache_path}", flush=True)
        except Exception:
            base_loaded = False

    if not base_loaded:
        base_scored, base_summary = evaluate_model_live(
            args.base_model,
            items,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )
        base_cache_path.write_text(
            json.dumps(
                {
                    "base_model": args.base_model,
                    "max_new_tokens": args.max_new_tokens,
                    "summary": base_summary,
                    "details": base_scored,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    all_details["base"] = base_scored
    summaries["Base Qwen2.5-0.5B"] = base_summary

    if args.finetuned_model or args.adapter_dir:
        ft_target = args.finetuned_model or args.base_model
        ft_adapter = None if args.finetuned_model else args.adapter_dir
        ft_scored, ft_summary = evaluate_model_live(
            ft_target,
            items,
            adapter_path=ft_adapter,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )
        all_details["aaip_v1"] = ft_scored
        summaries["AAIP-v1 (Fine-Tuned)"] = ft_summary

    md = render_markdown_report(summaries)
    (out_dir / "eval_report.md").write_text(md, encoding="utf-8")
    (out_dir / "eval_results.json").write_text(
        json.dumps({"summaries": summaries, "details": all_details}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(md)


if __name__ == "__main__":
    main()
