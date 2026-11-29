"""Comprehensive Integration & Counterexample Tests for AAIP Phase 6 Web Application.

Covers:
1. Persian RTL frontend contract, static assets, zero localhost hardcoding, and health API.
2. Continuous multi-turn SessionStore CRUD, path-traversal guards, Qwen `<think>` stripping,
   rolling memory summarization, and inline `/فکر` + `/مستقیم` mode overrides.
3. FastAPI SSE streaming headers (`text/event-stream`, `X-Accel-Buffering: no`) and full
   event lifecycle (`session`, `tool_call`, `rag_sources`, `web_sources`, `reconciliation`,
   `calculation`, `thinking`, `answer`, `done`).
4. Smart Persian math / Jalali / equation / unit extraction + non-trigger counterexamples.
5. Full RAG + Web + Reconciliation end-to-end turn + atomic document deletion (zero stale hits).
6. Adversarial file upload security (path traversal POSIX/Windows, disallowed `.py`/`.html`,
   oversized HTTP 413 mid-stream abort, fake PDF magic bytes, NUL bytes in `.txt`).
7. Real LLM tool-calling loop with toggle-disabled tool enforcement counterexample.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from aaip.app.orchestrator import (
    AAIPAgentOrchestrator,
    extract_calculation_expression,
    extract_inline_reconcile_pair,
)
from aaip.app.server import STATIC_DIR, create_app
from aaip.inference.chat_engine import ChatEngineConfig, SamplingProfile
from aaip.web.adapters import RawSearchHit, SearchEngineAdapter
from aaip.web.meta_search import MetaSearchConfig, MultiEngineMetaSearch


class _StubWebAdapter(SearchEngineAdapter):
    """Deterministic stub web adapter for offline/fast integration testing."""

    name = "wikipedia"

    def __init__(self, hits: list[RawSearchHit]) -> None:
        self._hits = hits
        self.calls: list[str] = []

    def is_configured(self) -> bool:
        return True

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency_days: int | None = None,
        timeout: float = 8.0,
        client: Any = None,
    ) -> list[RawSearchHit]:
        self.calls.append(query)
        return self._hits[:max_results]


def _parse_sse_stream(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse raw SSE text into ordered `(event_name, json_data)` tuples."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def _make_test_app(
    tmp_path: Path,
    *,
    web_hits: list[RawSearchHit] | None = None,
    max_upload_bytes: int = 256 * 1024,
    chat_config: ChatEngineConfig | None = None,
    hf_backend: Any | None = None,
) -> tuple[Any, _StubWebAdapter]:
    stub_adapter = _StubWebAdapter(web_hits or [])
    web_engine = MultiEngineMetaSearch(
        adapters={"wikipedia": stub_adapter},
        config=MetaSearchConfig(default_engines=("wikipedia",), enable_fallback_on_empty=False),
    )
    app = create_app(
        data_dir=tmp_path / "runtime",
        web_engine=web_engine,
        max_upload_bytes=max_upload_bytes,
        chat_config=chat_config,
    )
    if hf_backend is not None:
        app.state.orchestrator = AAIPAgentOrchestrator(
            session_store=app.state.session_store,
            dispatcher=app.state.dispatcher,
            chat_config=chat_config,
            backend_mode="huggingface",
            hf_backend=hf_backend,
        )
        # Re-bind the orchestrator inside the app by recreating with explicit orchestrator
        app = create_app(
            data_dir=tmp_path / "runtime",
            web_engine=web_engine,
            rag_manager=app.state.rag_manager,
            orchestrator=app.state.orchestrator,
            max_upload_bytes=max_upload_bytes,
        )
    return app, stub_adapter


# ---------------------------------------------------------------------------
# 1. Frontend RTL Contract, Relative URLs & Health
# ---------------------------------------------------------------------------


def test_frontend_rtl_and_no_localhost_hardcoding(tmp_path: Path) -> None:
    app, _ = _make_test_app(tmp_path)
    client = TestClient(app)

    res = client.get("/")
    assert res.status_code == 200
    assert 'lang="fa"' in res.text
    assert 'dir="rtl"' in res.text
    for toggle_id in ("toggleThinking", "toggleRag", "toggleWeb", "toggleReconcile", "toggleCalc"):
        assert toggle_id in res.text

    css_res = client.get("/static/styles.css")
    js_res = client.get("/static/app.js")
    assert css_res.status_code == 200
    assert js_res.status_code == 200
    # Browser-facing assets MUST use relative URLs, never localhost/127.0.0.1
    assert "127.0.0.1" not in js_res.text
    assert "localhost:" not in js_res.text
    assert "127.0.0.1" not in res.text

    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["backend_mode"] == "orchestrated"
    assert health["rag"]["num_documents"] == 0
    assert "wikipedia" in health["configured_web_engines"]


# ---------------------------------------------------------------------------
# 2. Math / Jalali / Unit Extraction + Non-Trigger Counterexamples
# ---------------------------------------------------------------------------


def test_expression_extractor_and_counterexamples() -> None:
    assert extract_calculation_expression("۴۳ میلیون تومان با ۱۰ درصد مالیات ارزش افزوده") == "vat(43000000, 10.0)"
    assert extract_calculation_expression("تبدیل تاریخ ۱۴۰۴/۰۱/۰۱ به میلادی") == "to_gregorian(1404, 1, 1)"
    assert extract_calculation_expression("تاریخ 2025-03-21 به شمسی چه روزی است؟") == "to_jalali(2025, 3, 21)"
    assert extract_calculation_expression("آیا سال ۱۴۰۳ کبیسه است؟") == "is_jalali_leap(1403)"
    assert extract_calculation_expression("۱۰۰ کیلومتر چند مایل است؟") == "convert(100, 'km', 'mile')"
    assert extract_calculation_expression("معادله 2x + 5 = 17 را حل کن") == "2*x + 5 = 17"
    assert extract_calculation_expression("حاصل ۴۳٬۰۰۰٬۰۰۰ × ۱٫۰۹ چقدر است؟") == "43000000 * 1.09"
    assert extract_calculation_expression("محاسبه کن: discount(500000, 20)") == "discount(500000, 20)"

    # Counterexamples that MUST NOT falsely trigger calculator!
    assert extract_calculation_expression("مدل Qwen2.5-0.5B در سال ۱۴۰۴ چگونه کار می‌کند؟") is None
    assert extract_calculation_expression("سلام خوبی؟") is None
    assert extract_calculation_expression("تفاوت Python 3.12 با نسخه قبلی چیست؟") is None
    assert extract_calculation_expression("2025-03-21") is None


def test_inline_reconciliation_extractor() -> None:
    pair = extract_inline_reconcile_pair(
        "سند داخلی می‌گوید نرخ مالیات در سال ۱۴۰۱ برابر ۹ درصد است اما منبع وب می‌گوید در سال ۱۴۰۴ نرخ ۱۰ درصد شده است. تطبیق بده"
    )
    assert pair is not None
    assert "۹ درصد" in pair[0]
    assert "۱۰ درصد" in pair[1]


# ---------------------------------------------------------------------------
# 3. Continuous Multi-Turn Sessions, Rolling Summary & Path Traversal Guard
# ---------------------------------------------------------------------------


def test_sessions_crud_and_path_traversal_blocked(tmp_path: Path) -> None:
    app, _ = _make_test_app(tmp_path)
    client = TestClient(app)

    create = client.post("/api/sessions", json={"title": "گفتگوی تست مالی", "default_mode": "auto"})
    assert create.status_code == 201
    sid = create.json()["session"]["session_id"]

    listed = client.get("/api/sessions").json()["sessions"]
    assert len(listed) == 1
    assert listed[0]["session_id"] == sid

    upd = client.patch(f"/api/sessions/{sid}", json={"title": "عنوان جدید"})
    assert upd.status_code == 200
    assert upd.json()["session"]["title"] == "عنوان جدید"

    # Counterexample: path traversal in session_id blocked cleanly
    bad = client.get("/api/sessions/..%2F..%2Fetc%2Fpasswd")
    assert bad.status_code in (400, 404)
    bad_body = client.post("/api/chat", json={"session_id": "../../evil", "message": "سلام"})
    assert bad_body.status_code == 400

    deleted = client.delete(f"/api/sessions/{sid}")
    assert deleted.status_code == 200
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_multi_turn_continuity_and_rolling_summary_without_think_bloat(tmp_path: Path) -> None:
    # Tight context budget forces rolling summary after a few turns
    tight_cfg = ChatEngineConfig(
        max_context_tokens=220,
        summary_trigger_ratio=0.55,
        recent_turns_to_keep=2,
    )
    app, _ = _make_test_app(tmp_path, chat_config=tight_cfg)
    client = TestClient(app)

    sid: str | None = None
    prompts = [
        "حاصل 1200 * 3 چقدر است؟",
        "حاصل 4500 * 2 چقدر است؟",
        "حاصل 8000 * 4 چقدر است؟",
        "تبدیل تاریخ ۱۴۰۴/۰۱/۰۱ به میلادی",
        "خلاصه گفتگوی ما تا اینجا چیه؟",
    ]
    saw_summary = False
    for p in prompts:
        resp = client.post(
            "/api/chat",
            json={
                "session_id": sid,
                "message": p,
                "enable_thinking": True,
                "enable_rag": False,
                "enable_web": False,
                "enable_reconcile": False,
                "enable_calculator": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        sid = body["session_id"]
        if body["context_was_summarized"]:
            saw_summary = True

    assert sid is not None
    assert saw_summary is True
    sess_data = client.get(f"/api/sessions/{sid}").json()["session"]
    assert len(sess_data["turns"]) == 5
    assert sess_data["memory_summary"].strip() != ""
    # Thinking traces persisted separately from clean assistant answers
    assert sess_data["turns"][0]["assistant_thinking"] is not None
    assert "<think>" not in sess_data["turns"][0]["assistant_answer"]
    # Final history question references actual completed prior turn count (4 prior turns)
    assert "4 نوبت قبلی" in sess_data["turns"][-1]["assistant_answer"]


# ---------------------------------------------------------------------------
# 4. Full SSE Streaming Turn: RAG + Web + Reconciliation + Calculator + Toggles
# ---------------------------------------------------------------------------


def test_sse_stream_rag_web_reconciliation_end_to_end(tmp_path: Path) -> None:
    web_hits = [
        RawSearchHit(
            engine="wikipedia",
            title="قانون مالیات ارزش افزوده ۱۴۰۴",
            url="https://fa.wikipedia.org/wiki/VAT_1404",
            snippet="در سال ۱۴۰۴ نرخ مالیات ارزش افزوده از ۹ درصد به ۱۰ درصد افزایش یافته است.",
            rank=1,
            published_at="2025-04-01",
        )
    ]
    app, stub_web = _make_test_app(tmp_path, web_hits=web_hits)
    client = TestClient(app)

    # 1) Paste internal Persian RAG document dated 1401 stating VAT = 9%
    paste = client.post(
        "/api/rag/text",
        json={
            "title": "آیین‌نامه حسابداری ۱۴۰۱",
            "filename": "accounting_guide_1401.md",
            "text": "# مالیات بر ارزش افزوده\nمطابق دستورالعمل سال ۱۴۰۱، نرخ مالیات ارزش افزوده ۹ درصد است.",
        },
    )
    assert paste.status_code == 201
    doc_id = paste.json()["document"]["doc_id"]
    assert paste.json()["added_chunks"] >= 1

    # 2) Stream SSE chat combining RAG + Web + Reconciliation + Deep Thinking
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={
            "message": "نرخ مالیات ارزش افزوده چقدر است؟",
            "enable_thinking": True,
            "enable_rag": True,
            "enable_web": True,
            "enable_reconcile": True,
            "enable_calculator": True,
            "rag_hops": 2,
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]
        assert stream_resp.headers.get("x-accel-buffering") == "no"
        raw_sse = "".join(stream_resp.iter_text())

    events = _parse_sse_stream(raw_sse)
    event_names = [e[0] for e in events]
    assert event_names[0] == "session"
    assert "tool_call" in event_names
    assert "rag_sources" in event_names
    assert "web_sources" in event_names
    assert "reconciliation" in event_names
    assert "thinking" in event_names
    assert "answer" in event_names
    assert event_names[-1] == "done"

    rag_ev = next(d for name, d in events if name == "rag_sources")
    web_ev = next(d for name, d in events if name == "web_sources")
    rec_ev = next(d for name, d in events if name == "reconciliation")
    assert len(rag_ev["hits"]) >= 1
    assert len(web_ev["results"]) == 1
    assert rec_ev["status"] == "conflict"
    assert rec_ev["verdict"] == "internal_document_outdated"
    assert rec_ev["preferred_source"] == "web"
    assert len(stub_web.calls) == 1

    # 3) Counterexample: Delete the RAG document -> ZERO stale chunks remain!
    del_res = client.delete(f"/api/rag/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["stats"]["num_chunks"] == 0
    search_after = client.post("/api/rag/search", json={"query": "مالیات ارزش افزوده", "top_k": 5, "hops": 1}).json()
    assert search_after["hits"] == []
    assert search_after["sufficient_evidence"] is False


def test_toggles_and_inline_directives_strictly_respected(tmp_path: Path) -> None:
    web_hits = [
        RawSearchHit(
            engine="wikipedia",
            title="نمونه وب",
            url="https://fa.wikipedia.org/wiki/Sample",
            snippet="متن نمونه وب",
            rank=1,
        )
    ]
    app, stub_web = _make_test_app(tmp_path, web_hits=web_hits)
    client = TestClient(app)

    # All tools & thinking disabled -> zero web calls, zero calculation, zero thinking
    res = client.post(
        "/api/chat",
        json={
            "message": "حاصل 50 * 4 چقدر است؟",
            "enable_thinking": False,
            "enable_rag": False,
            "enable_web": False,
            "enable_reconcile": False,
            "enable_calculator": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["thinking"] is None
    assert body["calculation"] is None
    assert body["web_sources"] is None
    assert stub_web.calls == []

    # Inline `/فکر` forces thinking even when `enable_thinking=False`
    res_think = client.post(
        "/api/chat",
        json={
            "session_id": body["session_id"],
            "message": "/فکر حاصل 25 * 4",
            "enable_thinking": False,
            "enable_rag": False,
            "enable_web": False,
            "enable_reconcile": False,
            "enable_calculator": True,
        },
    )
    assert res_think.status_code == 200
    body_t = res_think.json()
    assert body_t["thinking"] is not None
    assert body_t["calculation"]["result"] == "100"

    # Inline `/مستقیم` suppresses thinking even when `enable_thinking=True`
    res_direct = client.post(
        "/api/chat",
        json={
            "session_id": body["session_id"],
            "message": "/مستقیم حاصل 25 * 4",
            "enable_thinking": True,
            "enable_rag": False,
            "enable_web": False,
            "enable_reconcile": False,
            "enable_calculator": True,
        },
    )
    assert res_direct.status_code == 200
    assert res_direct.json()["thinking"] is None
    assert res_direct.json()["calculation"]["result"] == "100"


# ---------------------------------------------------------------------------
# 5. Adversarial File Upload Security Counterexamples
# ---------------------------------------------------------------------------


def test_upload_security_counterexamples(tmp_path: Path) -> None:
    app, _ = _make_test_app(tmp_path, max_upload_bytes=1024)
    client = TestClient(app)
    upload_dir = app.state.rag_manager.upload_dir

    # 1) Path traversal filename (POSIX & Windows) -> stored safely inside upload_dir only
    tr = client.post(
        "/api/rag/upload",
        files={"file": ("../../outside_secret.md", "# سند فارسی\nاین یک متن تست امن است.".encode("utf-8"), "text/markdown")},
    )
    assert tr.status_code == 201
    stored = tr.json()["document"]["stored_filename"]
    assert ".." not in stored
    assert "/" not in stored
    assert (upload_dir / stored).exists()
    assert not (tmp_path / "outside_secret.md").exists()

    # Windows-style traversal filename (`..\\..\\win_secret.txt`)
    tr_win = client.post(
        "/api/rag/upload",
        files={"file": ("..\\..\\win_secret.txt", "سند دوم برای تست مسیر ویندوزی و امنیت آپلود.".encode("utf-8"), "text/plain")},
    )
    assert tr_win.status_code == 201
    stored_win = tr_win.json()["document"]["stored_filename"]
    assert "\\" not in stored_win and ".." not in stored_win
    assert (upload_dir / stored_win).exists()

    # Duplicate upload detected cleanly
    dup = client.post(
        "/api/rag/upload",
        files={"file": ("copy.md", "# سند فارسی\nاین یک متن تست امن است.".encode("utf-8"), "text/markdown")},
    )
    assert dup.status_code == 201
    assert dup.json()["status"] == "duplicate"

    # 2) Disallowed dangerous file extensions (.py, .html, .js) -> HTTP 415
    for bad_name in ("evil.py", "xss.html", "payload.js", "run.sh"):
        r = client.post("/api/rag/upload", files={"file": (bad_name, b"print('hi')", "text/plain")})
        assert r.status_code == 415

    # 3) Oversized upload (> max_upload_bytes = 1024) -> HTTP 413 + no partial file left behind
    before_files = set(upload_dir.iterdir())
    huge = client.post("/api/rag/upload", files={"file": ("big.txt", b"A" * 5000, "text/plain")})
    assert huge.status_code == 413
    assert set(upload_dir.iterdir()) == before_files

    # 4) Fake PDF magic bytes -> HTTP 415
    fake_pdf = client.post(
        "/api/rag/upload",
        files={"file": ("spoof.pdf", b"<html><script>alert(1)</script></html>", "application/pdf")},
    )
    assert fake_pdf.status_code == 415
    assert fake_pdf.json()["detail"]["error_code"] == "invalid_pdf_magic"

    # 5) NUL bytes smuggled inside .txt -> HTTP 415
    bin_txt = client.post(
        "/api/rag/upload",
        files={"file": ("binary.txt", b"hello\x00world", "text/plain")},
    )
    assert bin_txt.status_code == 415
    assert bin_txt.json()["detail"]["error_code"] == "binary_in_text_file"


# ---------------------------------------------------------------------------
# 6. LLM Tool-Calling Loop & Disabled-Tool Guard Counterexample
# ---------------------------------------------------------------------------


class _FakeHFBackend:
    """Simulates a fine-tuned AAIP-Qwen2.5-0.5B model emitting `<think>` + `<tool_call>`."""

    def __init__(self, script: list[str]) -> None:
        self._script = list(script)
        self.calls: int = 0

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        sampling: SamplingProfile,
        prefill_prefix: str = "",
    ) -> str:
        idx = min(self.calls, len(self._script) - 1)
        self.calls += 1
        return self._script[idx]


def test_huggingface_tool_loop_and_disabled_tool_guard(tmp_path: Path) -> None:
    fake_llm = _FakeHFBackend(
        [
            '<think>ابتدا باید ضرب ۱۵ در ۸ را با ماشین‌حساب دقیق حساب کنم.</think>\n'
            '<tool_call>\n{"name": "calculate", "arguments": {"expression": "15 * 8"}}\n</tool_call>',
            '<think>پاسخ ۱۲۰ به دست آمد.</think>\nنتیجه دقیق برابر **۱۲۰** است.',
        ]
    )
    app, _ = _make_test_app(tmp_path, hf_backend=fake_llm)
    client = TestClient(app)

    res = client.post(
        "/api/chat",
        json={
            "message": "ضرب ۱۵ در ۸ چند می‌شود؟",
            "enable_thinking": True,
            "enable_calculator": True,
            "enable_rag": False,
            "enable_web": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["backend_mode"] == "huggingface"
    assert body["calculation"]["result"] == "120"
    assert "۱۲۰" in body["answer"]
    assert fake_llm.calls == 2

    # Counterexample: model tries to call `web_search` even though user disabled `enable_web=False`
    rogue_llm = _FakeHFBackend(
        [
            '<tool_call>\n{"name": "web_search", "arguments": {"query": "ایران"}}\n</tool_call>',
            "جستجوی وب غیرفعال است؛ بدون آن پاسخ می‌دهم.",
        ]
    )
    web_hits = [RawSearchHit(engine="wikipedia", title="T", url="https://fa.wikipedia.org/wiki/T", snippet="S", rank=1)]
    app2, stub_web = _make_test_app(tmp_path / "run2", web_hits=web_hits, hf_backend=rogue_llm)
    client2 = TestClient(app2)
    r2 = client2.post(
        "/api/chat",
        json={
            "message": "جستجو کن",
            "enable_web": False,
            "enable_rag": False,
            "enable_calculator": True,
        },
    )
    assert r2.status_code == 200
    assert stub_web.calls == []  # Disabled tool was strictly blocked!
    assert r2.json()["web_sources"] is None


# ---------------------------------------------------------------------------
# 7. Direct Calculator API Security Check
# ---------------------------------------------------------------------------


def test_direct_calculator_endpoint_and_rce_blocked(tmp_path: Path) -> None:
    app, _ = _make_test_app(tmp_path)
    client = TestClient(app)

    ok = client.post("/api/tools/calculate", json={"expression": "vat(10000000, 10)"}).json()
    assert ok["status"] == "ok"
    assert ok["result"] == "11000000"

    rce = client.post("/api/tools/calculate", json={"expression": "__import__('os').system('echo pwned')"}).json()
    assert rce["status"] == "error"


def test_ui_starter_prompts_all_succeed_end_to_end(tmp_path: Path) -> None:
    """Verify every clickable starter prompt in index.html executes cleanly."""
    app, _ = _make_test_app(tmp_path)
    client = TestClient(app)

    # Starter 1: Persian VAT calculation (43,000,000 * 1.10 = 47,300,000)
    r1 = client.post(
        "/api/chat",
        json={"message": "حاصل ۴۳٬۰۰۰٬۰۰۰ تومان با ۱۰ درصد مالیات ارزش افزوده چقدر می‌شود؟", "enable_web": False},
    ).json()
    assert r1["calculation"]["status"] == "ok"
    assert r1["calculation"]["result"] == "47300000"

    # Starter 2: Jalali astronomical conversion (Nowruz 1404 == 2025-03-21)
    r2 = client.post(
        "/api/chat",
        json={"message": "تبدیل تاریخ ۱۴۰۴/۰۱/۰۱ به میلادی چه تاریخی است؟", "enable_web": False},
    ).json()
    assert r2["calculation"]["status"] == "ok"
    assert r2["calculation"]["result"] == "2025-03-21"

    # Starter 3: Inline two-source reconciliation (1401 9% vs 1404 10% -> internal_document_outdated)
    r3 = client.post(
        "/api/chat",
        json={
            "message": "سند داخلی می‌گوید نرخ مالیات ارزش افزوده در سال ۱۴۰۱ برابر ۹ درصد است اما منبع وب در سال ۱۴۰۴ می‌گوید ۱۰ درصد شده است. لطفاً تطبیق بده.",
            "enable_web": False,
        },
    ).json()
    assert r3["reconciliation"] is not None
    assert r3["reconciliation"]["verdict"] == "internal_document_outdated"
    assert r3["reconciliation"]["preferred_source"] == "web"

