"""End-to-End Integration Tests for Wired Epistemic Runtime + FastAPI Server (Phases 0-9)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from aaip.app.server import create_app
from aaip.inference.epistemic_runtime import (
    EpistemicModelRouter,
    EpistemicRuntimeService,
    parse_inline_qwen_tool_calls,
)


def test_parse_inline_qwen_tool_calls_valid_and_truncated() -> None:
    raw = (
        "<think>تست ابزار</think>\n"
        '<tool_call>\n{"name": "bash", "arguments": {"command": "echo hi"}}\n</tool_call>'
    )
    cleaned, calls = parse_inline_qwen_tool_calls(raw)
    assert len(calls) == 1
    assert calls[0].name == "bash"
    assert calls[0].raw_arguments == {"command": "echo hi"}
    assert "<tool_call>" not in cleaned

    # Guard 3: truncated JSON safely yields __truncated__ call without raising
    trunc = '<tool_call>\n{"name": "bash", "arguments": {"command": "echo'
    _, bad_calls = parse_inline_qwen_tool_calls(trunc)
    assert bad_calls == []  # Unclosed tag ignored safely

    broken_closed = '<tool_call>\n{"name": "bash", "arguments": {BROKEN}\n</tool_call>'
    _, err_calls = parse_inline_qwen_tool_calls(broken_closed)
    assert len(err_calls) == 1
    assert err_calls[0].name == "__truncated__"


def test_e2e_epistemic_api_status_chat_discovery_vault_and_unlock_gate(tmp_path: Path) -> None:
    svc = EpistemicRuntimeService(
        data_dir=tmp_path / "runtime",
        router=EpistemicModelRouter(llm_base_url=""),
        dry_run_default=True,
        resolve_dns=False,
    )
    app = create_app(data_dir=tmp_path / "runtime", epistemic_service=svc)

    with TestClient(app) as client:
        # 1. Health & Epistemic Status
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["version"] == "2.0.0"
        assert health["epistemic"]["phase0_locks_verified"] is True
        assert health["epistemic"]["storage_engine"] == "sqlite3_fts5_float16"

        st = client.get("/api/epistemic/status").json()
        assert st["ok"] is True
        assert st["architecture_bits"] in (32, 64)
        assert st["discovery_dry_run_default"] is True

        # 2. Epistemic Chat Stream (Default Mode with real Phase 1 bash execution!)
        r_chat = client.post(
            "/api/epistemic/chat/stream",
            json={"message": "آیا 0.1 + 0.2 == 0.3 در پایتون درست است؟", "mode": "default"},
        )
        assert r_chat.status_code == 200
        body = r_chat.text
        assert "event: session" in body
        assert "event: answer" in body
        assert "0.30000000000000004 False" in body
        assert "event: done" in body

        # 3. Epistemic Chat Stream (Disagreement / Adversarial-DoRA Mode)
        r_adv = client.post(
            "/api/epistemic/chat/stream",
            json={"message": "همه دیتابیس‌ها با ایندکس روی تمام ستون‌ها سریع‌تر می‌شوند.", "mode": "disagreement"},
        )
        assert r_adv.status_code == 200
        assert "Adversarial-DoRA" in r_adv.text

        # 4. Voluntary ask_user interactive handoff
        r_ask = client.post(
            "/api/epistemic/chat/stream",
            json={"message": "بهترین دیتابیس چیست؟", "mode": "default"},
        )
        assert r_ask.status_code == 200
        assert "event: ask_user" in r_ask.text

        # 5. Phase 8 Binary Discovery in DRY-RUN mode -> logs without polluting cards.sqlite
        prop = "آیا 0.1 + 0.2 == 0.3 در پایتون دقیق است؟"
        d_dry = client.post(
            "/api/epistemic/discover",
            json={"proposition": prop, "category_slug": "programming/numerics", "dry_run": True},
        )
        assert d_dry.status_code == 200
        dry_json = d_dry.json()
        assert dry_json["status"] == "dry_run_logged"
        assert dry_json["commit_result"]["dry_run"] is True
        assert client.get("/api/vault/categories").json()["total_cards"] == 0
        dry_log = client.get("/api/vault/dry-run-log").json()
        assert len(dry_log["entries"]) == 1

        # 6. Phase 9 Binary Discovery LIVE commit -> Vault Explorer -> Short-Circuit Cache Hit!
        d_live = client.post(
            "/api/epistemic/discover",
            json={"proposition": prop, "category_slug": "programming/numerics", "dry_run": False},
        )
        assert d_live.status_code == 200
        live_json = d_live.json()
        assert live_json["status"] == "committed_live"
        assert live_json["commit_result"]["committed"] is True

        cats = client.get("/api/vault/categories").json()
        assert cats["total_cards"] == 1
        assert cats["categories"][0]["category_slug"] == "programming/numerics"

        vq = client.post(
            "/api/vault/query",
            json={"category_slug": "programming/numerics", "query": prop, "top_k": 3},
        ).json()
        assert vq["ok"] is True and vq["count"] == 1
        assert vq["cards"][0]["score"] > 0.85

        # Re-running discovery over SSE stream hits Step 0 Short-Circuit Cache immediately!
        d_stream = client.post(
            "/api/epistemic/discover/stream",
            json={"proposition": prop, "category_slug": "programming/numerics", "dry_run": False},
        )
        assert d_stream.status_code == 200
        assert "event: discovery_done" in d_stream.text
        assert "short_circuit_cache_hit" in d_stream.text

        # 7. Phase 9 Unlock Gate Diagnostic Endpoint
        gate = client.post("/api/epistemic/unlock-gate").json()
        assert gate["ok"] is True
        assert gate["phase0_sha256_locks_ok"] is True
        assert gate["test_a_false_premise_and_short_circuit_ok"] is True
        assert gate["test_b_v_quote_firewall_ok"] is True
