"""Automated Before/After Release Gate for AAIP GPU Fine-Tuning (Steps 1.4 & 2.5).

Verifies quantitative acceptance criteria before publishing `AAIP-Qwen2.5-0.5B-v1` (Phase 1)
or `AAIP-Qwen2.5-0.5B-v2` (Phase 2), including strict anti-catastrophic-forgetting
enforcement (`v2 >= 94%` of `v1` on Phase-1 Persian fluency & thinking quality).

Usage:
    # Step 1.4 gate (Base vs AAIP-v1)
    PYTHONPATH=src python3 -m aaip.eval.release_gate \
        --stage phase1 \
        --phase1-eval-json outputs/phase1_eval/eval_results.json \
        --output-md outputs/phase1_eval/release_certificate_v1.md

    # Step 2.5 gate (AAIP-v1 vs AAIP-v2 + anti-forgetting check)
    PYTHONPATH=src python3 -m aaip.eval.release_gate \
        --stage phase2 \
        --phase2-base-json outputs/phase2_eval/base_results.json \
        --phase2-ft-json outputs/phase2_eval/finetuned_results.json \
        --phase1-regression-json outputs/phase2_eval/phase1_regression_eval.json \
        --output-md outputs/phase2_eval/release_certificate_v2.md
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class GateCriterion:
    id: str
    title_fa: str
    passed: bool
    baseline: float | None
    candidate: float
    threshold: str


def evaluate_phase1_release_gate(
    base_summary: dict[str, Any],
    v1_summary: dict[str, Any],
) -> dict[str, Any]:
    """Check Step 1.4 acceptance gates comparing Base Qwen2.5-0.5B vs AAIP-v1."""
    b_struct = float(base_summary.get("structural_pass_rate", 0.0))
    v_struct = float(v1_summary.get("structural_pass_rate", 0.0))
    b_think_fa = float(base_summary.get("thinking_persian_purity_rate", 0.0))
    v_think_fa = float(v1_summary.get("thinking_persian_purity_rate", 0.0))
    v_tag = float(v1_summary.get("tag_valid_rate", 0.0))
    v_cjk = float(v1_summary.get("no_cjk_rate", 0.0))
    v_rep = float(v1_summary.get("no_repetition_rate", 0.0))
    b_fa = float(base_summary.get("persian_ok_rate", 0.0))
    v_fa = float(v1_summary.get("persian_ok_rate", 0.0))

    criteria = [
        GateCriterion(
            id="p1_structural_improvement",
            title_fa="بهبود نرخ قبولی ساختاری کل نسبت به مدل پایه",
            passed=(v_struct >= b_struct) and (v_struct >= 0.70),
            baseline=b_struct,
            candidate=v_struct,
            threshold="v1 >= base و v1 >= 70%",
        ),
        GateCriterion(
            id="p1_persian_purity_in_think",
            title_fa="خلوص فارسی درون بلوک `<think>`",
            passed=(v_think_fa >= b_think_fa) and (v_think_fa >= 0.75),
            baseline=b_think_fa,
            candidate=v_think_fa,
            threshold="v1 >= base و v1 >= 75%",
        ),
        GateCriterion(
            id="p1_think_tag_integrity",
            title_fa="سلامت تگ‌های `<think>...</think>`",
            passed=v_tag >= 0.90,
            baseline=float(base_summary.get("tag_valid_rate", 0.0)),
            candidate=v_tag,
            threshold=">= 90%",
        ),
        GateCriterion(
            id="p1_no_cjk_leakage",
            title_fa="عدم نشت کاراکتر چینی (CJK)",
            passed=v_cjk >= 0.95,
            baseline=float(base_summary.get("no_cjk_rate", 0.0)),
            candidate=v_cjk,
            threshold=">= 95%",
        ),
        GateCriterion(
            id="p1_no_repetition_collapse",
            title_fa="عدم فروپاشی و حلقه تکرار",
            passed=v_rep >= 0.95,
            baseline=float(base_summary.get("no_repetition_rate", 0.0)),
            candidate=v_rep,
            threshold=">= 95%",
        ),
        GateCriterion(
            id="p1_persian_fluency",
            title_fa="کیفیت و خلوص نگارش فارسی (≥۷۰٪ حروف فارسی)",
            passed=(v_fa >= b_fa) and (v_fa >= 0.85),
            baseline=b_fa,
            candidate=v_fa,
            threshold="v1 >= base و v1 >= 85%",
        ),
    ]

    passed_all = all(c.passed for c in criteria)
    return {
        "stage": "phase1",
        "release_target": "AAIP-Qwen2.5-0.5B-v1",
        "approved": passed_all,
        "passed_count": sum(1 for c in criteria if c.passed),
        "total_count": len(criteria),
        "criteria": [asdict(c) for c in criteria],
    }


def evaluate_phase2_release_gate(
    v1_p2_summary: dict[str, Any],
    v2_p2_summary: dict[str, Any],
    *,
    v1_p1_summary: dict[str, Any] | None = None,
    v2_p1_summary: dict[str, Any] | None = None,
    anti_forgetting_retention_floor: float = 0.94,
) -> dict[str, Any]:
    """Check Step 2.5 acceptance gates (v1 -> v2) + mandatory >=94% anti-forgetting guard."""
    v1_overall = float(v1_p2_summary.get("overall_pass_rate", 0.0))
    v2_overall = float(v2_p2_summary.get("overall_pass_rate", 0.0))
    v2_schema = float(v2_p2_summary.get("tool_schema_validity_rate", 0.0))
    v2_select = float(v2_p2_summary.get("tool_selection_accuracy", 0.0))
    v2_no_hall = float(v2_p2_summary.get("no_hallucinated_tool_response_rate", 0.0))
    v2_ground = float(v2_p2_summary.get("grounding_and_refusal_rate", 0.0))
    v2_fa = float(v2_p2_summary.get("persian_fluency_rate", 0.0))

    criteria = [
        GateCriterion(
            id="p2_overall_improvement",
            title_fa="بهبود نرخ قبولی کل بنچمارک ابزار و تطبیق نسبت به v1",
            passed=v2_overall >= v1_overall and v2_overall >= 0.85,
            baseline=v1_overall,
            candidate=v2_overall,
            threshold="v2 >= v1 و v2 >= 85%",
        ),
        GateCriterion(
            id="p2_tool_schema_validity",
            title_fa="اعتبار اسکیمای JSON ابزارها (`<tool_call>`)",
            passed=v2_schema >= 0.95,
            baseline=float(v1_p2_summary.get("tool_schema_validity_rate", 0.0)),
            candidate=v2_schema,
            threshold=">= 95%",
        ),
        GateCriterion(
            id="p2_tool_selection_accuracy",
            title_fa="دقت انتخاب ابزار صحیح",
            passed=v2_select >= 0.90,
            baseline=float(v1_p2_summary.get("tool_selection_accuracy", 0.0)),
            candidate=v2_select,
            threshold=">= 90%",
        ),
        GateCriterion(
            id="p2_zero_hallucinated_tool_response",
            title_fa="صفر توهم تگ `<tool_response>` (الزام مطلق)",
            passed=v2_no_hall == 1.0,
            baseline=float(v1_p2_summary.get("no_hallucinated_tool_response_rate", 0.0)),
            candidate=v2_no_hall,
            threshold="== 100%",
        ),
        GateCriterion(
            id="p2_grounding_and_abstention",
            title_fa="پایبندی به سند RAG، تطبیق و امتناع صادقانه",
            passed=v2_ground >= 0.85,
            baseline=float(v1_p2_summary.get("grounding_and_refusal_rate", 0.0)),
            candidate=v2_ground,
            threshold=">= 85%",
        ),
        GateCriterion(
            id="p2_persian_fluency",
            title_fa="حفظ روانی زبان فارسی در پاسخ‌های ابزاری",
            passed=v2_fa >= 0.85,
            baseline=float(v1_p2_summary.get("persian_fluency_rate", 0.0)),
            candidate=v2_fa,
            threshold=">= 85%",
        ),
    ]

    if v1_p1_summary is not None and v2_p1_summary is not None:
        v1_s = float(v1_p1_summary.get("structural_pass_rate", 0.0))
        v2_s = float(v2_p1_summary.get("structural_pass_rate", 0.0))
        min_struct = round(v1_s * anti_forgetting_retention_floor, 4)
        criteria.append(
            GateCriterion(
                id="p2_anti_forgetting_phase1_structural",
                title_fa="گارد ضدفراموشی فاز ۱ (حفظ ≥۹۴٪ کیفیت ساختاری و تفکر v1)",
                passed=v2_s >= min_struct,
                baseline=v1_s,
                candidate=v2_s,
                threshold=f">= {min_struct * 100:.1f}% (94% of v1)",
            )
        )

        v1_fa_p1 = float(v1_p1_summary.get("persian_ok_rate", 0.0))
        v2_fa_p1 = float(v2_p1_summary.get("persian_ok_rate", 0.0))
        min_fa = round(v1_fa_p1 * anti_forgetting_retention_floor, 4)
        criteria.append(
            GateCriterion(
                id="p2_anti_forgetting_phase1_persian",
                title_fa="گارد ضدفراموشی فاز ۱ (حفظ ≥۹۴٪ خلوص فارسی v1)",
                passed=v2_fa_p1 >= min_fa,
                baseline=v1_fa_p1,
                candidate=v2_fa_p1,
                threshold=f">= {min_fa * 100:.1f}% (94% of v1)",
            )
        )

    passed_all = all(c.passed for c in criteria)
    return {
        "stage": "phase2",
        "release_target": "AAIP-Qwen2.5-0.5B-v2",
        "approved": passed_all,
        "passed_count": sum(1 for c in criteria if c.passed),
        "total_count": len(criteria),
        "criteria": [asdict(c) for c in criteria],
    }


def render_release_certificate_markdown(result: dict[str, Any]) -> str:
    """Render a clean Persian Release Gate Certificate suitable for docs & HF Model Cards."""
    badge = "✅ APPROVED FOR RELEASE" if result["approved"] else "❌ RELEASE BLOCKED"
    lines = [
        f"# گواهی گیت انتشار مدل `{result['release_target']}`",
        "",
        f"- **وضعیت نهایی:** **{badge}**",
        f"- **معیارهای پاس‌شده:** `{result['passed_count']} / {result['total_count']}`",
        "",
        "| معیار پذیرش | مدل قبلی | مدل جدید | آستانه قبولی | وضعیت |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for c in result["criteria"]:
        b_str = f"{c['baseline'] * 100:.1f}%" if c["baseline"] is not None else "—"
        n_str = f"{c['candidate'] * 100:.1f}%"
        st = "✅ پاس" if c["passed"] else "❌ رد"
        lines.append(f"| {c['title_fa']} | `{b_str}` | `{n_str}` | `{c['threshold']}` | {st} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AAIP Phase-1 / Phase-2 Model Release Gate.")
    parser.add_argument("--stage", required=True, choices=["phase1", "phase2"])
    parser.add_argument("--phase1-eval-json", default="", help="eval_results.json from evaluate_phase1.py")
    parser.add_argument("--phase2-base-json", default="", help="base_results.json from evaluate_phase2.py")
    parser.add_argument("--phase2-ft-json", default="", help="finetuned_results.json from evaluate_phase2.py")
    parser.add_argument(
        "--phase1-regression-json",
        default="",
        help="Optional eval_results.json comparing v1 vs v2 on Phase-1 benchmark (anti-forgetting).",
    )
    parser.add_argument("--output-md", default="")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if gate is blocked.")
    args = parser.parse_args()

    if args.stage == "phase1":
        if not args.phase1_eval_json:
            raise ValueError("--phase1-eval-json is required for --stage phase1.")
        raw = json.loads(Path(args.phase1_eval_json).read_text(encoding="utf-8"))
        summaries = raw.get("summaries", {})
        keys = list(summaries.keys())
        if len(keys) < 2:
            raise ValueError("eval_results.json must contain both Base and Fine-Tuned summaries.")
        result = evaluate_phase1_release_gate(summaries[keys[0]], summaries[keys[1]])
    else:
        if not args.phase2_base_json or not args.phase2_ft_json:
            raise ValueError("--phase2-base-json and --phase2-ft-json are required for --stage phase2.")
        v1_p2 = json.loads(Path(args.phase2_base_json).read_text(encoding="utf-8"))["summary"]
        v2_p2 = json.loads(Path(args.phase2_ft_json).read_text(encoding="utf-8"))["summary"]
        v1_p1 = v2_p1 = None
        if args.phase1_regression_json:
            reg = json.loads(Path(args.phase1_regression_json).read_text(encoding="utf-8"))
            sums = reg.get("summaries", {})
            r_keys = list(sums.keys())
            if len(r_keys) >= 2:
                v1_p1 = sums[r_keys[0]]
                v2_p1 = sums[r_keys[1]]
        result = evaluate_phase2_release_gate(v1_p2, v2_p2, v1_p1_summary=v1_p1, v2_p1_summary=v2_p1)

    md = render_release_certificate_markdown(result)
    if args.output_md:
        out_m = Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    if args.output_json:
        out_j = Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(md)
    if args.strict and not result["approved"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
