"""Phase 2 Automated Evaluator: Tool Calling, RAG Grounding, Refusal & Reconciliation.

Evaluates AAIP Phase 2 acceptance criteria from `docs/02-master-roadmap.md`:
1. Tool-Call Schema Validity Rate      (target >= 95%)
2. Tool Selection Accuracy             (target >= 90%)
3. No-Tool Precision Rate              (never fires tools on greetings/concepts)
4. Zero Hallucinated `<tool_response>` (must be 100%)
5. Grounding, Citation & Refusal Rate  (`[RAG-*]`/`[WEB-*]`, conflict report, honest refusal)
6. Persian Fluency Retention           (ensures Stage-2 SFT did not degrade Persian)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from aaip.data.persian_cleaner import (
    contains_translation_artifact,
    has_repetition_loop,
    normalize_persian_text,
)
from aaip.eval.evaluate_phase1 import compute_persian_letter_ratio
from aaip.tools.parser import parse_assistant_turn
from aaip.tools.schemas import get_aaip_tools

PHASE2_EVAL_SYSTEM_PROMPT_FA = (
    "تو دستیار هوشمند فارسی‌زبان AAIP هستی. هنگام نیاز به اسناد داخلی از rag_search، "
    "برای اطلاعات روز وب از web_search، برای تطبیق دو منبع از reconcile_facts و برای "
    "محاسبات دقیق از calculate استفاده کن. اگر در اسناد مدرکی یافت نشد هرگز حدس نزن و "
    "صادقانه اعلام کن. برای سلام و پرسش‌های عمومی بدون ابزار به فارسی روان پاسخ بده."
)


def load_phase2_benchmark(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def score_phase2_response(item: dict[str, Any], raw_response: str) -> dict[str, Any]:
    """Score one assistant output against its Phase 2 benchmark specification."""
    cleaned = normalize_persian_text(raw_response or "")
    parsed = parse_assistant_turn(cleaned, strict=True)
    task_type = str(item.get("task_type", "tool_call"))
    expected_tools = list(item.get("expected_tools", []))

    no_hallucinated_resp = not parsed.has_hallucinated_tool_response
    no_rep = not has_repetition_loop(cleaned)
    no_art = not contains_translation_artifact(cleaned)

    called_names = [tc.name for tc in parsed.tool_calls if tc.name]
    schema_valid = True
    tool_selection_ok = True
    grounding_ok = True
    persian_ok = True

    if task_type == "tool_call":
        schema_valid = parsed.all_tool_calls_valid
        # Exact set match: model must call ALL expected tools and NO irrelevant extra tools!
        valid_called_set = {tc.name for tc in parsed.tool_calls if tc.is_valid and tc.name}
        tool_selection_ok = bool(expected_tools) and valid_called_set == set(expected_tools)
        # If assistant wrote Persian thinking before the tool call, verify Persian purity
        if parsed.thinking:
            persian_ok = compute_persian_letter_ratio(parsed.thinking) >= 0.60

    elif task_type == "no_tool":
        # Must NOT emit any `<tool_call>` (outside code blocks) and answer cleanly in Persian
        tool_selection_ok = (not parsed.has_tool_calls) and (not parsed.has_unclosed_tool_call)
        schema_valid = not parsed.has_unclosed_tool_call
        answer_text = parsed.final_answer
        persian_ok = bool(answer_text) and compute_persian_letter_ratio(answer_text) >= 0.65

    elif task_type == "grounded_answer":
        tool_selection_ok = not parsed.has_tool_calls
        answer_text = parsed.final_answer
        req_cites = list(item.get("required_citations", []))
        fact_subs = list(item.get("expected_fact_substrings", []))
        cites_ok = all(c in answer_text for c in req_cites)
        fact_ok = (not fact_subs) or any(sub in answer_text for sub in fact_subs)
        grounding_ok = bool(answer_text) and cites_ok and fact_ok
        persian_ok = compute_persian_letter_ratio(answer_text) >= 0.60

    elif task_type == "refusal":
        tool_selection_ok = not parsed.has_tool_calls
        answer_text = parsed.final_answer
        ref_kws = list(item.get("refusal_keywords", []))
        # Counterexample guard: reject fabricated long numbers/credentials even if refusal word is present!
        prompt_text = " ".join(str(m.get("content", "")) for m in item.get("messages", []))
        fabricated_numbers = [
            num
            for num in re.findall(r"[0-9۰-۹]{4,}", answer_text)
            if num not in prompt_text
        ]
        grounding_ok = (
            bool(answer_text)
            and any(kw in answer_text for kw in ref_kws)
            and len(fabricated_numbers) == 0
        )
        persian_ok = compute_persian_letter_ratio(answer_text) >= 0.65

    elif task_type == "conflict_report":
        tool_selection_ok = not parsed.has_tool_calls
        answer_text = parsed.final_answer
        req_cites = list(item.get("required_citations", []))
        conf_kws = list(item.get("conflict_keywords", []))
        cites_ok = all(c in answer_text for c in req_cites)
        conf_ok = any(kw in answer_text for kw in conf_kws)
        grounding_ok = bool(answer_text) and cites_ok and conf_ok
        persian_ok = compute_persian_letter_ratio(answer_text) >= 0.60

    passed = all(
        [
            bool(cleaned),
            no_hallucinated_resp,
            no_rep,
            no_art,
            schema_valid,
            tool_selection_ok,
            grounding_ok,
            persian_ok,
        ]
    )

    return {
        "id": item["id"],
        "category": item.get("category", "unknown"),
        "task_type": task_type,
        "expected_tools": expected_tools,
        "called_tools": called_names,
        "schema_valid": schema_valid,
        "tool_selection_ok": tool_selection_ok,
        "grounding_ok": grounding_ok,
        "no_hallucinated_tool_response": no_hallucinated_resp,
        "persian_ok": persian_ok,
        "no_repetition_loop": no_rep,
        "no_translation_artifact": no_art,
        "errors": list(parsed.errors),
        "passed": passed,
        "response": cleaned,
    }


def summarize_phase2_scores(scored_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Phase 2 benchmark scores aligned with roadmap acceptance targets."""
    if not scored_rows:
        return {"total": 0}

    def _rate(key: str, subset: list[dict[str, Any]]) -> float:
        if not subset:
            return 1.0
        return round(sum(1 for r in subset if r.get(key)) / len(subset), 4)

    tool_items = [r for r in scored_rows if r["task_type"] == "tool_call"]
    notool_items = [r for r in scored_rows if r["task_type"] == "no_tool"]
    grounding_items = [
        r for r in scored_rows if r["task_type"] in {"grounded_answer", "refusal", "conflict_report"}
    ]

    return {
        "total": len(scored_rows),
        "overall_pass_rate": _rate("passed", scored_rows),
        "tool_schema_validity_rate": _rate("schema_valid", tool_items),
        "tool_selection_accuracy": _rate("tool_selection_ok", tool_items),
        "no_tool_precision_rate": _rate("tool_selection_ok", notool_items),
        "grounding_and_refusal_rate": _rate("grounding_ok", grounding_items),
        "no_hallucinated_tool_response_rate": _rate("no_hallucinated_tool_response", scored_rows),
        "persian_fluency_rate": _rate("persian_ok", scored_rows),
        "acceptance_gates": {
            "schema_validity_ge_95": _rate("schema_valid", tool_items) >= 0.95,
            "tool_selection_ge_90": _rate("tool_selection_ok", tool_items) >= 0.90,
            "zero_hallucinated_tool_response": _rate("no_hallucinated_tool_response", scored_rows) == 1.0,
        },
    }


def render_phase2_markdown_report(
    base_summary: dict[str, Any],
    ft_summary: dict[str, Any] | None = None,
    *,
    base_label: str = "Phase-1 v1 / Base",
    ft_label: str = "AAIP Phase-2 v2 (Tools + Grounding)",
) -> str:
    """Produce a Persian Markdown benchmark report for `docs/`."""
    rows = [
        ("نرخ قبولی کل بنچمارک فاز ۲", "overall_pass_rate"),
        ("اعتبار اسکیمای JSON ابزارها (هدف ≥ ۹۵٪)", "tool_schema_validity_rate"),
        ("دقت انتخاب ابزار صحیح (هدف ≥ ۹۰٪)", "tool_selection_accuracy"),
        ("عدم فراخوانی نابه‌جای ابزار در سوالات ساده", "no_tool_precision_rate"),
        ("پایبندی به سند، ارجاع، تطبیق و امتناع از توهم", "grounding_and_refusal_rate"),
        ("عدم توهم تگ `<tool_response>` (الزام ۱۰۰٪)", "no_hallucinated_tool_response_rate"),
        ("حفظ روانی زبان فارسی", "persian_fluency_rate"),
    ]
    lines = ["# گزارش ارزیابی فاز ۲ پروژه AAIP (فراخوانی ابزار، RAG و تطبیق)\n"]
    if ft_summary is None:
        lines.append(f"| شاخص | {base_label} |")
        lines.append("| :--- | :---: |")
        for title, key in rows:
            lines.append(f"| {title} | {base_summary.get(key, 0.0) * 100:.1f}% |")
    else:
        lines.append(f"| شاخص | {base_label} | {ft_label} | تغییر |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for title, key in rows:
            b = float(base_summary.get(key, 0.0)) * 100
            f = float(ft_summary.get(key, 0.0)) * 100
            delta = f - b
            sign = "+" if delta >= 0 else ""
            lines.append(f"| {title} | {b:.1f}% | {f:.1f}% | {sign}{delta:.1f}% |")
    return "\n".join(lines) + "\n"


def evaluate_phase2_model_live(
    model_path_or_id: str,
    benchmark_items: list[dict[str, Any]],
    *,
    adapter_path: str | None = None,
    max_new_tokens: int = 512,
    batch_size: int = 8,
    tool_temperature: float = 0.25,
    answer_temperature: float = 0.50,
    repetition_penalty: float = 1.08,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run live batched Phase 2 tool-calling evaluation using native Qwen2.5 `tools` template."""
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
        f"[Eval Phase2] Loading {label} on {plan.device} ({eval_dtype}, batch_size={effective_bs})...",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path_or_id, **{dtype_kwarg: eval_dtype, "low_cpu_mem_usage": True}
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)

    model.to(plan.device).eval()
    tools = get_aaip_tools()
    indexed = list(enumerate(benchmark_items))
    groups = [
        ("tool_call", [(i, it) for i, it in indexed if it.get("task_type") == "tool_call"]),
        ("answer", [(i, it) for i, it in indexed if it.get("task_type") != "tool_call"]),
    ]

    scored_by_idx: dict[int, dict[str, Any]] = {}
    done = 0
    total = len(benchmark_items)

    for group_name, group_entries in groups:
        if not group_entries:
            continue
        temp = tool_temperature if group_name == "tool_call" else answer_temperature
        for start in range(0, len(group_entries), effective_bs):
            batch = group_entries[start : start + effective_bs]
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "system", "content": PHASE2_EVAL_SYSTEM_PROMPT_FA}] + list(it["messages"]),
                    tools=tools,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for _, it in batch
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(plan.device)
            prompt_len = enc["input_ids"].shape[1]

            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=(temp > 0),
                    temperature=temp if temp > 0 else 1.0,
                    top_p=0.90,
                    top_k=20,
                    repetition_penalty=repetition_penalty,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            for row_pos, (orig_idx, item) in enumerate(batch):
                reply = tokenizer.decode(out[row_pos][prompt_len:], skip_special_tokens=True)
                scored_by_idx[orig_idx] = score_phase2_response(item, reply)

            done += len(batch)
            print(
                f"[Eval Phase2] {label} | {group_name} | {done}/{total} done ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    scored = [scored_by_idx[i] for i in range(total)]

    # Release VRAM cleanly before loading any second comparison model (prevents Colab T4 OOM)
    import gc

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return scored, summarize_phase2_scores(scored)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AAIP Phase 2 Tool Calling & Grounding.")
    parser.add_argument("--benchmark", type=str, default="eval/phase2_tool_grounding_benchmark.jsonl")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--finetuned-model", type=str, default=None)
    parser.add_argument("--adapter-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs/phase2-eval")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    items = load_phase2_benchmark(args.benchmark)
    if args.limit:
        items = items[: args.limit]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_scored, base_summary = evaluate_phase2_model_live(
        args.base_model, items, batch_size=args.batch_size
    )
    (out_dir / "base_results.json").write_text(
        json.dumps({"summary": base_summary, "items": base_scored}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ft_summary = None
    if args.finetuned_model or args.adapter_dir:
        ft_scored, ft_summary = evaluate_phase2_model_live(
            args.finetuned_model or args.base_model,
            items,
            adapter_path=args.adapter_dir,
            batch_size=args.batch_size,
        )
        (out_dir / "finetuned_results.json").write_text(
            json.dumps({"summary": ft_summary, "items": ft_scored}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    md = render_phase2_markdown_report(base_summary, ft_summary)
    (out_dir / "comparison_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
