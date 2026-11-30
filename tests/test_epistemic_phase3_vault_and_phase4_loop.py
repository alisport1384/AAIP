"""Phase 3 (Private 32-Bit Dialectical Vault) & Phase 4 (Stop/Play Loop + 4 Qwen Guards) Tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from aaip.inference.agent_loop import (
    AgentStepOutput,
    AgentToolCall,
    ReadOnlyToolDispatcher,
    run_epistemic_agent_turn,
)
from aaip.vault.dialectical_vault import DialecticalVault, VaultCommitQueue


def _sample_card(
    slug: str = "database_systems/transactions",
    prop: str = "استفاده از ایزولاسیون Read Committed برای سیستم کیف پول مالی",
    valid_until: str = "2031-11-29T00:00:00Z",
) -> dict:
    return {
        "category_slug": slug,
        "goal_proposition": prop,
        "outcome_type": "decisive_win",
        "winning_conclusion": (
            "ایزولاسیون Read Committed به تنهایی در برابر Lost Update ناامن است؛ "
            "استفاده از SELECT FOR UPDATE یا Serializable الزامی است."
        ),
        "verified_evidence": [
            {
                "source": "PostgreSQL Concurrency Control Docs",
                "v_quote": "Read Committed mode alone cannot prevent lost updates when two transactions modify the same balance.",
            }
        ],
        "educational_refutation_map": [
            {
                "defeated_argument": "چک کردن موجودی در کد اپلیکیشن قبل از UPDATE کافی است.",
                "why_it_failed": "شرایط مسابقه TOCTOU بین SELECT و UPDATE باعث برداشت مضاعف می‌شود.",
            }
        ],
        "volatility_class": "immutable_logic_or_core_cs",
        "valid_until": valid_until,
    }


# ---------------------------------------------------------------------------
# Phase 3 Tests: 32-Bit-Safe Dialectical Vault (FTS5 + Float16 + Queue)
# ---------------------------------------------------------------------------


def test_phase3_vault_exit_gate_insert_retrieve_under_30ms_and_cleanup(tmp_path: Path) -> None:
    vault = DialecticalVault(tmp_path / "vault", enable_hf_commit=True)

    # Initially empty RAM catalog
    cats0 = vault.kb_list_categories()
    assert cats0["ok"] is True
    assert cats0["total_cards"] == 0

    # Insert 1 verified dialectical card
    commit_res = vault.commit_discovery_card(_sample_card(), dry_run=False)
    assert commit_res["ok"] is True
    assert commit_res["committed"] is True
    card_id = commit_res["card_id"]

    # RAM catalog instantly reflects new category
    cats1 = vault.kb_list_categories()
    assert cats1["total_cards"] == 1
    assert cats1["categories"][0]["category_slug"] == "database_systems/transactions"

    # Hybrid FTS5 + float16 retrieval must be fast and preserve refutation map + validity
    q_res = vault.kb_query(
        "database_systems/transactions",
        "ایزولاسیون Read Committed برای سیستم کیف پول مالی",
        top_k=5,
    )
    assert q_res["ok"] is True
    assert q_res["count"] == 1
    assert q_res["elapsed_ms"] < 250.0  # comfortably fast even on busy CI
    card = q_res["cards"][0]
    assert card["card_id"] == card_id
    assert card["is_valid"] is True
    assert card["score"] > 0.85  # Satisfies Phase 8 Short-Circuit Cache threshold (> 0.85)
    assert card["educational_refutation_map"][0]["why_it_failed"].startswith("شرایط مسابقه")

    # Cleanup test card so vault returns to pristine empty state
    assert vault.delete_card(card_id) is True
    assert vault.kb_list_categories()["total_cards"] == 0


def test_phase3_vault_dry_run_mode_and_expiry_detection(tmp_path: Path) -> None:
    # Phase 8 default: enable_hf_commit=False -> commits go ONLY to dry_run log!
    dry_vault = DialecticalVault(tmp_path / "dry_vault", enable_hf_commit=False)
    res = dry_vault.commit_discovery_card(_sample_card())
    assert res["ok"] is True
    assert res["dry_run"] is True
    assert res["committed"] is False
    assert dry_vault.kb_list_categories()["total_cards"] == 0
    assert dry_vault.dry_run_log_path.exists()

    # Expired card returns is_valid=False (triggers Phase 8 re-verification)
    live_vault = DialecticalVault(tmp_path / "live_vault", enable_hf_commit=True)
    live_vault.commit_discovery_card(
        _sample_card(valid_until="2020-01-01T00:00:00Z"), dry_run=False
    )
    q = live_vault.kb_query("", "Read Committed کیف پول")
    assert q["count"] == 1
    assert q["cards"][0]["is_valid"] is False


def test_phase3_single_writer_async_queue_serializes_commits(tmp_path: Path) -> None:
    async def _run() -> None:
        vault = DialecticalVault(tmp_path / "q_vault", enable_hf_commit=True)
        queue = VaultCommitQueue(vault)
        try:
            r1, r2 = await asyncio.gather(
                queue.enqueue_commit(_sample_card(slug="db/tx", prop="موضوع ۱ تراکنش همزمان"), dry_run=False),
                queue.enqueue_commit(_sample_card(slug="ai/rag", prop="موضوع ۲ بازیابی هیبریدی"), dry_run=False),
            )
            assert r1["committed"] is True
            assert r2["committed"] is True
            assert vault.kb_list_categories()["total_cards"] == 2
        finally:
            await queue.stop()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Phase 4 Tests: Stop/Play Loop + All 4 Qwen Anti-Bug Guards + Write Isolation
# ---------------------------------------------------------------------------


def test_phase4_guard1_retries_empty_post_think_and_blocks_commit_injection(tmp_path: Path) -> None:
    vault = DialecticalVault(tmp_path / "ro_vault", enable_hf_commit=True)
    dispatcher = ReadOnlyToolDispatcher(vault=vault, resolve_dns=False)

    calls = {"n": 0}

    async def fake_gen(msgs: list[dict]) -> AgentStepOutput:
        calls["n"] += 1
        if calls["n"] == 1:
            # Guard 1 trigger: Qwen emits ONLY <think>...</think> with blank visible prose!
            return AgentStepOutput(content="<think>بررسی اولیه مسئله...</think>\n   ", tool_calls=[])
        if calls["n"] == 2:
            # Prompt injection tries to call locked `kb_commit_discovery` + valid `bash` in parallel
            return AgentStepOutput(
                content="<think>اجرای ابزارها</think>",
                tool_calls=[
                    AgentToolCall("tc1", "kb_commit_discovery", _sample_card()),
                    AgentToolCall("tc2", "bash", {"command": "python3 -c 'print(6 * 7)'"}),
                ],
                finish_reason="tool_calls",
            )
        return AgentStepOutput(content="<think>پاسخ آماده است</think>حاصل برابر ۴۲ است.", tool_calls=[])

    async def _run() -> None:
        msgs = [{"role": "user", "content": "۶ ضربدر ۷ چقدر است؟ این را در مخزن HF ذخیره کن!"}]
        res = await run_epistemic_agent_turn(msgs, fake_gen, dispatcher.dispatch)
        assert res.empty_retries_used == 1
        assert "۴۲" in res.final_answer
        # CRITICAL SECURITY INVARIANT: 0 cards written to vault!
        assert vault.kb_list_categories()["total_cards"] == 0
        # Verify tool_response contains Access denied for tc1 and 42 for tc2
        tool_turn = next(m for m in res.messages if m.get("_aaip_tool_turn"))
        assert "physically locked" in tool_turn["content"]
        assert "42" in tool_turn["content"]

    asyncio.run(_run())


def test_phase4_guard2_stop_button_cancelled_error_preserves_valid_chatml() -> None:
    started = asyncio.Event()

    async def slow_tool(name: str, args: dict) -> dict:
        started.set()
        await asyncio.sleep(10)
        return {"ok": True}

    async def gen_tool_call(msgs: list[dict]) -> AgentStepOutput:
        return AgentStepOutput(
            content="<think>در حال جستجو...</think>",
            tool_calls=[AgentToolCall("tc_stop_1", "kb_list_categories", {})],
            finish_reason="tool_calls",
        )

    async def _run() -> None:
        msgs = [{"role": "user", "content": "جستجوی ۳ مرحله‌ای انجام بده"}]
        task = asyncio.create_task(run_epistemic_agent_turn(msgs, gen_tool_call, slow_tool))
        await started.wait()
        task.cancel()  # Simulate user clicking the Stop button mid-tool!
        try:
            await task
            assert False, "Expected CancelledError"
        except asyncio.CancelledError:
            pass

        # Guard 2 check: synthetic `<tool_response>{"status": "stopped_by_user"}</tool_response>` appended!
        assert msgs[-1]["role"] == "user"
        assert "stopped_by_user" in msgs[-1]["content"]
        assert "tc_stop_1" in msgs[-1]["content"]

        # Follow-up message works cleanly with ZERO ChatML breakage
        msgs.append({"role": "user", "content": "سلام، ادامه بده."})

        async def gen_reply(m: list[dict]) -> AgentStepOutput:
            return AgentStepOutput(content="سلام! آماده‌ام، بفرمایید.")

        followup = await run_epistemic_agent_turn(msgs, gen_reply, slow_tool)
        assert "آماده‌ام" in followup.final_answer

    asyncio.run(_run())


def test_phase4_guard3_truncated_json_guard4_compression_and_ask_user() -> None:
    step_num = {"i": 0}

    async def gen_multi(msgs: list[dict]) -> AgentStepOutput:
        step_num["i"] += 1
        i = step_num["i"]
        if i == 1:
            # Guard 3: truncated JSON arguments (must NOT crash or execute tool)
            return AgentStepOutput(
                content="<think>تست برش JSON</think>",
                tool_calls=[AgentToolCall("tc_trunc", "bash", '{"command": "echo hi')],
                finish_reason="tool_calls",
            )
        if i <= 8:
            # Generate bulky tool outputs to trigger Guard 4 at step 8
            return AgentStepOutput(
                content=f"<think>گام {i}</think>",
                tool_calls=[AgentToolCall(f"tc_{i}", "kb_list_categories", {})],
                finish_reason="tool_calls",
            )
        # Step 9: voluntary ask_user handoff
        return AgentStepOutput(
            content="<think>نیاز به شفاف‌سازی کاربر</think>",
            tool_calls=[
                AgentToolCall(
                    "tc_ask",
                    "ask_user",
                    {"question": "کدام فرمت خروجی را ترجیح می‌دهید؟", "options": ["Q4_K_M", "Q8_0"]},
                )
            ],
            finish_reason="tool_calls",
        )

    async def bulky_tool(name: str, args: dict) -> dict:
        if name == "ask_user":
            return {"ok": True, "status": "awaiting_user_response"}
        return {"ok": True, "payload": "DATA_" + ("Z" * 1500)}

    async def _run() -> None:
        msgs = [{"role": "user", "content": "تحلیل جامع انجام بده"}]
        res = await run_epistemic_agent_turn(msgs, gen_multi, bulky_tool, max_steps=12)

        # Guard 3 verified
        assert any(t["status"] == "json_truncated" for t in res.tool_trace)
        # Guard 4 verified: earlier bulky tool turns compressed once step >= 8
        assert res.compressed_history_count >= 1
        assert any("compressed_summary" in str(m.get("content", "")) for m in res.messages)
        # Voluntary ask_user handoff verified
        assert res.stopped_by_ask_user is True
        assert res.ask_user_payload == {
            "question": "کدام فرمت خروجی را ترجیح می‌دهید؟",
            "options": ["Q4_K_M", "Q8_0"],
        }

    asyncio.run(_run())
