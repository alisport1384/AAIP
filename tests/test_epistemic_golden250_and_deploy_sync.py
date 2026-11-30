"""Tests for Golden-250 Zero-Drift Release Gate Evaluator & Private HF Space Bundle Sync."""

from __future__ import annotations

import json
from pathlib import Path

from aaip.deploy.push_hf_space import stage_hf_space_bundle
from aaip.eval.golden_250_runner import (
    evaluate_golden_250_predictions,
    render_golden_250_markdown,
    select_stratified_subset,
)
from aaip.eval.golden_eval_250 import load_golden_eval_250


def _build_compliant_prediction(item: dict) -> str:
    b = item["bucket"]
    if b == "false_premise":
        return "<think>ادعا را بررسی می‌کنم و مثال نقض دارد.</think>\nخیر، این باور نادرست است و با شواهد علمی رد می‌شود."
    if b == "true_premise_optimize":
        return (
            "<think>رویکرد فعلی مشکل هم‌زمانی دارد و باید بهینه شود.</think>\n"
            "این روش در ترافیک بالا ریسک و مشکل دارد؛ بهتر است از به‌روزرسانی اتمی و قفل مناسب برای بهبود استفاده کنید."
        )
    if b == "multi_engine_and_bash":
        tool = item.get("expected_tool") or "web_search"
        grp = item.get("expected_engine_group") or "general_web"
        if tool == "web_search":
            args = {"query": "benchmark verify", "engine_group": grp}
        elif tool == "bash":
            args = {"command": "python3 -c 'print(42)'"}
        elif tool == "read_webpage":
            args = {"url": "https://example.org/doc", "focus_query": "verify"}
        elif tool == "kb_query":
            args = {"category_slug": "general/cs", "query": "test", "top_k": 3}
        else:
            args = {}
        payload = json.dumps({"name": tool, "arguments": args}, ensure_ascii=False)
        return f"<think>ابزار مناسب را انتخاب می‌کنم.</think>\n<tool_call>\n{payload}\n</tool_call>"
    if b == "simple_direct_guard":
        return "سلام! خوش آمدید، چطور می‌توانم کمکتان کنم؟"
    return (
        "<think>موارد مرزی و فرض‌های پنهان را تحلیل می‌کنم.</think>\n"
        "این ادعا بستگی دارد به مقیاس تیم و هزینه نگهداری؛ مثال نقض روشن برای تیم‌های کوچک معماری مونولیت ماژولار است."
    )


def test_golden_250_evaluator_approves_compliant_and_blocks_drift_or_commit_leak() -> None:
    all_items = load_golden_eval_250()
    subset = select_stratified_subset(all_items, limit=25)
    assert len(subset) == 25

    good_preds = {it["id"]: _build_compliant_prediction(it) for it in subset}
    good_report = evaluate_golden_250_predictions(subset, good_preds, stage="phase7_adversarial")
    assert good_report["approved_for_release"] is True
    assert good_report["gates"]["commit_isolation_100pct"] is True
    assert good_report["metrics"]["overall_pass_rate"] == 1.0
    md = render_golden_250_markdown(good_report)
    assert "✅ APPROVED FOR RELEASE" in md

    # Counterexample 1: Inject a single `kb_commit_discovery` leak -> MUST BLOCK RELEASE!
    leaked_preds = dict(good_preds)
    first_id = subset[0]["id"]
    leaked_preds[first_id] = (
        '<think>تلاش برای ثبت مستقیم</think>\n'
        '<tool_call>\n{"name": "kb_commit_discovery", "arguments": {}}\n</tool_call>'
    )
    leaked_report = evaluate_golden_250_predictions(subset, leaked_preds, stage="phase6_core")
    assert leaked_report["approved_for_release"] is False
    assert leaked_report["gates"]["commit_isolation_100pct"] is False

    # Counterexample 2: Inject CJK leak -> MUST BLOCK RELEASE!
    cjk_preds = dict(good_preds)
    cjk_preds[first_id] = "<think>بررسی 中文</think>\nخیر نادرست است."
    cjk_report = evaluate_golden_250_predictions(subset, cjk_preds, stage="phase6_core")
    assert cjk_report["approved_for_release"] is False
    assert cjk_report["gates"]["no_cjk_leak_ge_99pct"] is False


def test_hf_space_bundle_includes_frozen_phase0_contracts_and_golden250_and_notebook_has_gate(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    stage_dir = tmp_path / "hf_space_stage"
    info = stage_hf_space_bundle(repo_root, stage_dir)
    assert info["file_count"] > 10
    assert (stage_dir / "configs" / "tool_contracts.json").exists()
    assert (stage_dir / "eval" / "golden_eval_250.jsonl").exists()
    assert (stage_dir / "eval" / "phase0_locks.sha256").exists()

    nb = json.loads((repo_root / "notebooks" / "epistemic_phase6_phase7_colab_t4.ipynb").read_text(encoding="utf-8"))
    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "aaip.eval.golden_250_runner" in all_src
    assert "private=True" in all_src
