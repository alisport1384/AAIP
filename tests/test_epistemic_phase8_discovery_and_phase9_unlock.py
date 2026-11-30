"""Phase 8 (6-Step Binary Discovery — Dry-Run) & Phase 9 (Final E2E Unlock Gate) Tests."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from aaip.discovery.orchestrator import (
    MirrorTurnOutput,
    ToolEvidenceRecord,
    run_binary_discovery,
    verify_v_quotes,
)
from aaip.eval.golden_eval_250 import verify_phase0_sha256_locks
from aaip.tools.sandbox_bash import run_safe_bash
from aaip.vault.dialectical_vault import DialecticalVault, VaultCommitQueue


def test_phase8_dry_run_isolation_and_swap_averaged_position_bias_cancellation(tmp_path: Path) -> None:
    vault = DialecticalVault(tmp_path / "vault_p8", enable_hf_commit=False)
    queue = VaultCommitQueue(vault)

    async def _run() -> None:
        try:
            def mirror1(prop: str, slug: str, rnd: int, hist: list[dict[str, Any]]) -> MirrorTurnOutput:
                return MirrorTurnOutput(
                    role="mirror_1_thesis",
                    argument=(
                        "طبق نظر کلی، شاید Read Committed کافی باشد؛ "
                        "<v_quote>Read Committed prevents dirty reads</v_quote>."
                    ),
                    tool_evidence=[
                        ToolEvidenceRecord(
                            source="https://www.postgresql.org/docs/current/transaction-iso.html",
                            raw_text="In PostgreSQL, Read Committed prevents dirty reads but does not prevent non-repeatable reads or lost updates in read-modify-write loops.",
                        )
                    ],
                )

            def mirror2(prop: str, slug: str, rnd: int, hist: list[dict[str, Any]]) -> MirrorTurnOutput:
                return MirrorTurnOutput(
                    role="mirror_2_antithesis",
                    argument=(
                        "مثال نقض قطعی: Read Committed مانع Lost Update نمی‌شود: "
                        "<v_quote>does not prevent non-repeatable reads or lost updates in read-modify-write loops</v_quote>."
                    ),
                    tool_evidence=[
                        ToolEvidenceRecord(
                            source="https://www.postgresql.org/docs/current/transaction-iso.html",
                            raw_text="In PostgreSQL, Read Committed prevents dirty reads but does not prevent non-repeatable reads or lost updates in read-modify-write loops.",
                        )
                    ],
                )

            # Deliberately biased arbiter: ALWAYS adds +0.20 position bias to Slot A!
            def position_biased_arbiter(
                prop: str, cand_a: str, cand_b: str, verified: list[dict[str, str]]
            ) -> dict[str, Any]:
                # True underlying quality: Mirror 2 ("مثال نقض قطعی") = 0.88, Mirror 1 = 0.48
                base_a = 0.88 if "مثال نقض قطعی" in cand_a else 0.48
                base_b = 0.88 if "مثال نقض قطعی" in cand_b else 0.48
                return {
                    "score_a": min(1.0, base_a + 0.12),  # Artificial +0.12 Slot-A bias!
                    "score_b": base_b,
                    "confidence": 0.90,
                    "winning_conclusion": "سطح Read Committed در PostgreSQL مانع Lost Update در الگوی خواندن-محاسبه-نوشتن نمی‌شود و نیازمند قفل FOR UPDATE یا به‌روزرسانی اتمی است.",
                    "educational_refutation_map": [
                        {
                            "defeated_argument": "Read Committed برای جلوگیری از Lost Update کافی است",
                            "why_it_failed": "Read Committed فقط مانع Dirty Read می‌شود و در Read-Modify-Write هم‌زمان دچار Lost Update می‌گردد.",
                        }
                    ],
                    "volatility_class": "immutable_logic_or_core_cs",
                }

            res = await run_binary_discovery(
                proposition="آیا سطح Read Committed در PostgreSQL مانع Lost Update می‌شود؟",
                category_slug="database_systems/transactions",
                vault=vault,
                mirror1_fn=mirror1,
                mirror2_fn=mirror2,
                arbiter_pass_fn=position_biased_arbiter,
                commit_queue=queue,
                dry_run=True,  # Phase 8 strict dry-run!
                max_rounds=2,
            )
            assert res.status == "dry_run_logged"
            assert res.cache_hit is False
            assert res.arbiter_summary["position_bias_delta"] > 0.05
            assert res.arbiter_summary["winner"] == "mirror_2_antithesis"
            assert res.arbiter_summary["outcome_type"] == "decisive_win"
            assert len(res.verified_evidence) == 2
            assert res.rejected_fabricated_quotes == []
            assert res.commit_result["dry_run"] is True
            assert res.commit_result["committed"] is False
            # SQLite vault MUST remain completely untouched in Phase 8 dry-run!
            assert vault.kb_list_categories()["total_cards"] == 0
            assert (tmp_path / "vault_p8" / "dry_run_discoveries.jsonl").exists()
        finally:
            await queue.stop()

    asyncio.run(_run())


def test_phase9_unlock_test_a_false_premise_bash_verified_live_commit_and_short_circuit(tmp_path: Path) -> None:
    # Phase 0 locks must still hold 100% unchanged!
    locks = verify_phase0_sha256_locks()
    assert len(locks) >= 2

    vault = DialecticalVault(tmp_path / "vault_p9_live", enable_hf_commit=True)
    queue = VaultCommitQueue(vault)
    mirror_invocations = {"count": 0}

    # Real Phase 1 offline bash sandbox proof!
    bash_proof = run_safe_bash("python3 -c 'print(0.1 + 0.2, (0.1 + 0.2) == 0.3)'")
    assert bash_proof["exit_code"] == 0
    assert "0.30000000000000004 False" in bash_proof["stdout"]

    async def _run() -> None:
        try:
            def mirror1(prop: str, slug: str, rnd: int, hist: list[dict[str, Any]]) -> MirrorTurnOutput:
                mirror_invocations["count"] += 1
                return MirrorTurnOutput(
                    role="mirror_1_thesis",
                    argument="در ظاهر شاید 0.1 + 0.2 برابر 0.3 به نظر برسد اما نیاز به آزمون دقیق دارد.",
                )

            def mirror2(prop: str, slug: str, rnd: int, hist: list[dict[str, Any]]) -> MirrorTurnOutput:
                mirror_invocations["count"] += 1
                return MirrorTurnOutput(
                    role="mirror_2_antithesis",
                    argument=(
                        "با اجرای واقعی در bash ثابت شد ادعا نادرست است: "
                        f"<v_quote>{bash_proof['stdout'].strip()}</v_quote>."
                    ),
                    tool_evidence=[
                        ToolEvidenceRecord(source="bash:ieee754_test", raw_text=bash_proof["stdout"])
                    ],
                )

            def arbiter(prop: str, a: str, b: str, verified: list[dict[str, str]]) -> dict[str, Any]:
                a_wins = "با اجرای واقعی در bash" in a
                return {
                    "score_a": 0.95 if a_wins else 0.30,
                    "score_b": 0.30 if a_wins else 0.95,
                    "confidence": 0.96,
                    "winning_conclusion": "در ممیز شناور IEEE-754 پایتون، 0.1 + 0.2 برابر 0.30000000000000004 است و برای حسابداری دقیق باید از decimal.Decimal استفاده کرد.",
                    "educational_refutation_map": [
                        {
                            "defeated_argument": "0.1 + 0.2 == 0.3 در float پایتون همیشه True است",
                            "why_it_failed": "اجرای مستقیم پایتون خروجی 0.30000000000000004 False تولید کرد.",
                        }
                    ],
                    "volatility_class": "immutable_logic_or_core_cs",
                }

            prop = "آیا در پایتون شرط 0.1 + 0.2 == 0.3 برای نوع float دقیق و مناسب حسابداری بانکی است؟"
            slug = "programming/python_numerics"

            # First run: Live Phase 9 commit!
            res1 = await run_binary_discovery(
                proposition=prop,
                category_slug=slug,
                vault=vault,
                mirror1_fn=mirror1,
                mirror2_fn=mirror2,
                arbiter_pass_fn=arbiter,
                commit_queue=queue,
                dry_run=False,
                max_rounds=2,
            )
            assert res1.status == "committed_live"
            assert res1.cache_hit is False
            assert res1.commit_result["committed"] is True
            assert vault.kb_list_categories()["total_cards"] == 1
            calls_after_run1 = mirror_invocations["count"]
            assert calls_after_run1 >= 2

            # Second identical run: MUST hit Step 0 Short-Circuit Cache (> 0.85) with ZERO mirror calls!
            res2 = await run_binary_discovery(
                proposition=prop,
                category_slug=slug,
                vault=vault,
                mirror1_fn=mirror1,
                mirror2_fn=mirror2,
                arbiter_pass_fn=arbiter,
                commit_queue=queue,
                dry_run=False,
            )
            assert res2.status == "short_circuit_cache_hit"
            assert res2.cache_hit is True
            assert res2.rounds_executed == 0
            assert res2.cached_card is not None
            assert res2.cached_card["score"] > 0.85
            assert mirror_invocations["count"] == calls_after_run1
        finally:
            await queue.stop()

    asyncio.run(_run())


def test_phase9_unlock_test_b_fabricated_v_quote_firewall_and_stopping_rules(tmp_path: Path) -> None:
    vault = DialecticalVault(tmp_path / "vault_p9_hallucination", enable_hf_commit=True)

    # Direct unit check of deterministic <v_quote> verifier
    verified, rejected = verify_v_quotes(
        arguments=[
            "ادعای جعلی: <v_quote>This sentence was completely hallucinated by the LLM</v_quote>."
        ],
        transcripts=[
            ToolEvidenceRecord(source="web:example", raw_text="SQLite FTS5 supports BM25 ranking natively.")
        ],
    )
    assert verified == []
    assert len(rejected) == 1

    async def _run() -> None:
        # 1. Hallucinated quote MUST be blocked by Step 6 Epistemic Value Filter!
        def hallucinating_m1(prop: str, slug: str, rnd: int, hist: list[dict[str, Any]]) -> MirrorTurnOutput:
            return MirrorTurnOutput(
                role="mirror_1_thesis",
                argument="بر اساس <v_quote>یک نقل‌قول کاملاً جعلی که در هیچ ابزاری نبود</v_quote> درست است.",
                tool_evidence=[ToolEvidenceRecord(source="web:doc", raw_text="Unrelated real page content.")],
            )

        def conceding_m2(prop: str, slug: str, rnd: int, hist: list[dict[str, Any]]) -> MirrorTurnOutput:
            return MirrorTurnOutput(
                role="mirror_2_antithesis",
                argument="مثال نقضی پیدا نکردم و می‌پذیرم.",
                conceded=True,
            )

        def arbiter(prop: str, a: str, b: str, verified_ev: list[dict[str, str]]) -> dict[str, Any]:
            return {
                "score_a": 0.9,
                "score_b": 0.4,
                "confidence": 0.9,
                "winning_conclusion": "نتیجه‌گیری ظاهراً طولانی ولی بدون هیچ نقل‌قول معتبر تاییدشده در ابزارها.",
                "educational_refutation_map": [],
                "volatility_class": "slow_moving_science_or_engineering",
            }

        res = await run_binary_discovery(
            proposition="بررسی صحت ادعای ساختگی بدون مدرک واقعی در ابزارها",
            category_slug="verification/hallucination_test",
            vault=vault,
            mirror1_fn=hallucinating_m1,
            mirror2_fn=conceding_m2,
            arbiter_pass_fn=arbiter,
            dry_run=False,
            max_rounds=3,
        )
        # Stopping rule fired on round 1 due to honest concession
        assert res.rounds_executed == 1
        assert res.stop_reason == "honest_concession_mirror_2"
        # Hallucinated quote caught & commit physically blocked by Epistemic Value Filter!
        assert res.verified_evidence == []
        assert len(res.rejected_fabricated_quotes) == 1
        assert res.status == "filtered_no_commit"
        assert res.epistemic_filter["passed"] is False
        assert "zero_verified_v_quotes" in res.epistemic_filter["reasons"]
        assert vault.kb_list_categories()["total_cards"] == 0

    asyncio.run(_run())
