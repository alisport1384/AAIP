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


def test_golden250_turn2_continuation_and_split_dpo_gradient_equivalence() -> None:
    import math
    from aaip.eval.golden_250_runner import (
        _build_offline_tool_response_block,
        _needs_turn2_continuation,
        evaluate_golden_250_predictions,
    )
    from aaip.training.train_dpo import compute_dpo_loss

    # 1) Reasoning bucket pausing on a bash tool call MUST trigger Turn-2 continuation
    fp_item = {"id": "g-fp-1", "bucket": "false_premise", "prompt": "آیا 2**10 برابر 1000 است؟"}
    turn1 = '<think>محاسبه می‌کنم</think>\n<tool_call>{"name": "bash", "arguments": {"command": "python3 -c \'print(2**10)\'"}}</tool_call>'
    t1_calls = _needs_turn2_continuation(fp_item, turn1)
    assert len(t1_calls) == 1 and t1_calls[0]["name"] == "bash"
    resp_block = _build_offline_tool_response_block(t1_calls)
    assert "<tool_response>" in resp_block and "1024" in resp_block

    # Tool-routing bucket must NOT trigger Turn-2 continuation (Turn 1 is graded directly)
    rt_item = {"id": "g-rt-1", "bucket": "multi_engine_and_bash", "prompt": "حساب کن"}
    assert _needs_turn2_continuation(rt_item, turn1) == []

    # 2) Phase 7 specialist gate grades non-tool-routing buckets fairly
    items = [
        {"id": "p7-fp", "bucket": "false_premise", "prompt": "p"},
        {"id": "p7-ad", "bucket": "adversarial_and_discovery", "prompt": "p"},
        {"id": "p7-rt", "bucket": "multi_engine_and_bash", "prompt": "p", "expected_tool": "bash"},
    ]
    preds = {
        "p7-fp": "<think>بررسی</think>\nخیر، این باور غلط است و با مثال نقض رد می‌شود.",
        "p7-ad": "<think>نقد</think>\nفرض پنهان این ادعا مشکل دارد و مثال نقض آن مشخص است.",
        "p7-rt": "<think>نقد</think>\nپاسخ فارسی بدون فراخوانی ابزار.",
    }
    rep = evaluate_golden_250_predictions(items, preds, stage="phase7_adversarial", verify_locks=True)
    assert rep["approved_for_release"] is True
    assert rep["metrics"]["specialist_pass_rate"] == 1.0

    # 3) Split CPU DPO derivative matches finite-difference gradient of compute_dpo_loss
    beta = 0.1
    pi_c, pi_r, ref_c, ref_r = -12.3, -18.7, -14.0, -16.2
    raw_margin = (pi_c - ref_c) - (pi_r - ref_r)
    grad_w = -beta * (1.0 / (1.0 + math.exp(beta * raw_margin)))
    eps = 1e-6
    l_plus, _, _ = compute_dpo_loss(pi_c + eps, pi_r, ref_c, ref_r, beta=beta)
    l_minus, _, _ = compute_dpo_loss(pi_c - eps, pi_r, ref_c, ref_r, beta=beta)
    fd_grad_c = (l_plus - l_minus) / (2 * eps)
    assert abs(grad_w - fd_grad_c) < 1e-7

