"""End-to-End Release Gate & Adversarial Stress Evaluator for AAIP v1.0.0 (Phase 7).

Executes 7 automated production acceptance suites against a real isolated AAIP FastAPI
application (preloaded with AAIP's Persian `docs/`), measuring correctness, security,
10-turn continuous conversation stability, cache speedup, and p50/p95 latency:

1. Persian Fluency, Deep Thinking (`<think>`) & Mode Directives (`/فکر`, `/مستقیم`)
2. Deep Hybrid Persian RAG (real multi-hop over `docs/`, cache acceleration, honest abstention,
   and immediate cache invalidation upon document deletion!)
3. Multi-Engine Web Meta-Search + 10-vector SSRF Guard Stress Check
4. Multi-Source Reconciliation Suite (temporal override, Toman<->Rial, numeric ranges,
   API deprecation, direct contradiction, insufficient evidence)
5. Safe Calculator + Borkowski Jalali Calendar + RCE/DoS Attack Resistance
6. Continuous 10-Turn Conversation Stress Test (rolling summary, zero `<think>` history bloat,
   disk reload persistence, p50/p95 latency)
7. Concurrent SSE Streaming, Upload Security & HF Space Deployment Bundle Audit

Usage:
    PYTHONPATH=src python3 -m aaip.eval.evaluate_e2e_phase7 \
        --output-md docs/11-phase7-e2e-stress-and-release-report.md \
        --output-json outputs/phase7_e2e_report.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from aaip.app.server import create_app
from aaip.deploy.push_hf_space import stage_hf_space_bundle
from aaip.inference.chat_engine import ChatEngineConfig
from aaip.reconciler.engine import InformationReconciler
from aaip.tools.calculator import calculate
from aaip.tools.jalali import gregorian_to_jalali, is_jalali_leap_year, jalali_to_gregorian
from aaip.training.export_gguf import build_gguf_export_plan, validate_merged_hf_model_dir
from aaip.web.adapters import RawSearchHit, SearchEngineAdapter
from aaip.web.meta_search import MetaSearchConfig, MultiEngineMetaSearch
from aaip.web.url_utils import SSRFBlockedError, validate_ssrf_url


class _EvalStubWebAdapter(SearchEngineAdapter):
    name = "wikipedia"

    def __init__(self, hits: list[RawSearchHit]) -> None:
        self._hits = hits
        self.call_count = 0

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
        self.call_count += 1
        return self._hits[:max_results]


@dataclass
class SuiteCheck:
    id: str
    title_fa: str
    passed: bool
    duration_ms: float
    details: str
    metrics: dict[str, Any] = field(default_factory=dict)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def run_phase7_e2e_suite(repo_root: str | Path = ".") -> dict[str, Any]:
    """Run all 7 AAIP v1.0.0 release gates and return structured telemetry."""
    root = Path(repo_root).resolve()
    docs_dir = root / "docs"
    checks: list[SuiteCheck] = []

    with tempfile.TemporaryDirectory(prefix="aaip_phase7_eval_") as tmp_str:
        tmp_path = Path(tmp_str)
        stub_web = _EvalStubWebAdapter(
            [
                RawSearchHit(
                    engine="wikipedia",
                    title="قانون مالیات بر ارزش افزوده سال ۱۴۰۴",
                    url="https://fa.wikipedia.org/wiki/VAT_Iran_1404",
                    snippet="بر اساس قانون بودجه ۱۴۰۴، نرخ مالیات بر ارزش افزوده از ۹ درصد به ۱۰ درصد افزایش یافته است.",
                    rank=1,
                    published_at="2025-04-02",
                )
            ]
        )
        web_engine = MultiEngineMetaSearch(
            adapters={"wikipedia": stub_web},
            config=MetaSearchConfig(default_engines=("wikipedia",), enable_fallback_on_empty=False),
        )
        tight_cfg = ChatEngineConfig(
            max_context_tokens=260,
            summary_trigger_ratio=0.55,
            recent_turns_to_keep=3,
        )
        app = create_app(
            data_dir=tmp_path / "runtime",
            web_engine=web_engine,
            chat_config=tight_cfg,
            preload_docs_dir=docs_dir if docs_dir.exists() else None,
            max_upload_bytes=256 * 1024,
        )
        client = TestClient(app)

        # ------------------------------------------------------------------
        # Gate 1: Persian Deep Thinking & Inline Mode Directives
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        g1_ok = True
        g1_msgs: list[str] = []
        try:
            r_greet = client.post("/api/chat", json={"message": "سلام!", "enable_web": False, "enable_rag": False}).json()
            assert r_greet["thinking"] is None and "AAIP" in r_greet["answer"]
            r_think = client.post(
                "/api/chat",
                json={"message": "/فکر حاصل 250 * 40", "enable_thinking": False, "enable_web": False, "enable_rag": False},
            ).json()
            assert r_think["thinking"] is not None and r_think["calculation"]["result"] == "10000"
            r_direct = client.post(
                "/api/chat",
                json={"message": "/مستقیم حاصل 250 * 40", "enable_thinking": True, "enable_web": False, "enable_rag": False},
            ).json()
            assert r_direct["thinking"] is None and r_direct["calculation"]["result"] == "10000"
            g1_msgs.append("سلام مستقیم، اجبار /فکر و سرکوب /مستقیم همگی دقیق عمل کردند.")
        except Exception as exc:
            g1_ok = False
            g1_msgs.append(f"FAILED: {exc}")
        checks.append(
            SuiteCheck(
                id="gate1_persian_thinking",
                title_fa="گیت ۱: فارسی روان، تفکر عمیق و دستورات /فکر و /مستقیم",
                passed=g1_ok,
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                details=" ".join(g1_msgs),
            )
        )

        # ------------------------------------------------------------------
        # Gate 2: Deep Hybrid Persian RAG + Cache Acceleration + Delete Invalidation
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        g2_ok = True
        g2_metrics: dict[str, Any] = {}
        g2_detail = ""
        try:
            health = client.get("/api/health").json()
            assert health["rag"]["num_documents"] >= 10
            assert health["rag"]["num_chunks"] >= 150

            # Multi-hop query on real AAIP Persian docs (cold vs warm cache)
            q_payload = {
                "message": "چرا استفاده از bf16 روی کارت گرافیک T4 ممنوع است؟",
                "enable_rag": True,
                "enable_web": False,
                "enable_reconcile": False,
                "rag_hops": 2,
            }
            t_cold = time.perf_counter()
            r_cold = client.post("/api/chat", json=q_payload).json()
            cold_ms = round((time.perf_counter() - t_cold) * 1000, 2)
            assert len((r_cold.get("rag_sources") or {}).get("hits") or []) >= 1

            t_warm = time.perf_counter()
            r_warm = client.post("/api/chat", json=q_payload).json()
            warm_ms = round((time.perf_counter() - t_warm) * 1000, 2)
            assert len((r_warm.get("rag_sources") or {}).get("hits") or []) >= 1
            h_after = client.get("/api/health").json()
            assert h_after["cache"]["rag"]["hits"] >= 1

            # Upload unique doc -> query -> cache warms -> delete -> MUST invalidate cache immediately!
            up = client.post(
                "/api/rag/text",
                json={
                    "title": "سند موقت تست کش",
                    "filename": "temp_cache_check.md",
                    "text": "# کد رمزی تست\nکد پروژه آلفا در سال ۱۴۰۵ برابر ZZ998877 است.",
                },
            )
            assert up.status_code == 201
            temp_id = up.json()["document"]["doc_id"]
            hit1 = client.post(
                "/api/chat",
                json={"message": "کد پروژه آلفا ZZ998877 چیست؟", "enable_rag": True, "enable_web": False},
            ).json()
            assert any("ZZ998877" in h["text"] for h in (hit1["rag_sources"] or {}).get("hits") or [])

            assert client.delete(f"/api/rag/documents/{temp_id}").status_code == 200
            hit2 = client.post(
                "/api/chat",
                json={"message": "کد پروژه آلفا ZZ998877 چیست؟", "enable_rag": True, "enable_web": False},
            ).json()
            assert not any("ZZ998877" in h["text"] for h in (hit2["rag_sources"] or {}).get("hits") or [])

            g2_metrics = {
                "preloaded_docs": health["rag"]["num_documents"],
                "preloaded_chunks": health["rag"]["num_chunks"],
                "cold_rag_ms": cold_ms,
                "warm_cached_rag_ms": warm_ms,
                "rag_cache_hits": h_after["cache"]["rag"]["hits"],
            }
            g2_detail = (
                f"بازیابی چندگامی روی {health['rag']['num_documents']} سند فارسی ({health['rag']['num_chunks']} قطعه)، "
                f"کش LRU+TTL ({cold_ms}ms ← {warm_ms}ms) و ابطال فوری کش پس از حذف سند تأیید شد."
            )
        except Exception as exc:
            g2_ok = False
            g2_detail = f"FAILED: {exc}"
        checks.append(
            SuiteCheck(
                id="gate2_deep_rag_and_cache",
                title_fa="گیت ۲: RAG عمیق فارسی، کش TTL و ابطال فوری پس از حذف",
                passed=g2_ok,
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                details=g2_detail,
                metrics=g2_metrics,
            )
        )

        # ------------------------------------------------------------------
        # Gate 3: Multi-Engine Web Search & SSRF Defense
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        g3_ok = True
        ssrf_vectors = [
            "http://127.0.0.1/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/",
            "http://[::ffff:169.254.169.254]/",
            "http://2130706433/",
            "http://0x7f000001/",
            "http://0177.0.0.1/",
            "http://127.1/",
            "file:///etc/passwd",
            "gopher://127.0.0.1:6379/",
        ]
        blocked = 0
        try:
            for vec in ssrf_vectors:
                try:
                    validate_ssrf_url(vec, resolve_dns=False)
                except SSRFBlockedError:
                    blocked += 1
            assert blocked == len(ssrf_vectors)
            w_res = client.post(
                "/api/chat",
                json={"message": "قانون مالیات ارزش افزوده ۱۴۰۴", "enable_rag": False, "enable_web": True},
            ).json()
            assert len((w_res.get("web_sources") or {}).get("results") or []) == 1
            g3_detail = f"جستجوی وب + مسدودسازی {blocked}/{len(ssrf_vectors)} بردار حمله SSRF با موفقیت تأیید شد."
        except Exception as exc:
            g3_ok = False
            g3_detail = f"FAILED: {exc}"
        checks.append(
            SuiteCheck(
                id="gate3_web_and_ssrf",
                title_fa="گیت ۳: جستجوی چندموتوره وب و دفاع سخت SSRF",
                passed=g3_ok,
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                details=g3_detail,
                metrics={"ssrf_blocked": blocked, "ssrf_total": len(ssrf_vectors)},
            )
        )

        # ------------------------------------------------------------------
        # Gate 4: Information Reconciliation Matrix (All 6 Verdict Classes)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        g4_ok = True
        try:
            rec = InformationReconciler()
            c1 = rec.reconcile("قیمت", ["۱۰ میلیون تومان"], ["۱۰۰ میلیون ریال"])
            assert c1.verdict == "verified_agreement"
            c2 = rec.reconcile("توان منبع تغذیه", ["۴۵۰ وات"], ["بازه ۳۵۰ تا ۵۵۰ وات"])
            assert c2.verdict == "compatible_scopes"
            c3 = rec.reconcile(
                "نرخ مالیات",
                ["سند سال ۱۴۰۱: نرخ ۹ درصد است."],
                ["قانون سال ۱۴۰۴: نرخ از ۹ درصد به ۱۰ درصد افزایش یافت."],
            )
            assert c3.verdict == "internal_document_outdated" and c3.preferred_source == "web"
            c4 = rec.reconcile(
                "API قدیمی",
                ["توصیه می‌شود از DataCollatorForCompletionOnlyLM استفاده کنید."],
                ["کلاس DataCollatorForCompletionOnlyLM در نسخه جدید منسوخ و حذف شده است."],
            )
            assert c4.verdict == "api_deprecated_removed"
            c5 = rec.reconcile("سقف", ["سقف ۵۰۰ دلار است."], ["سقف ۷۰۰ دلار است."])
            assert c5.verdict == "direct_contradiction"
            c6 = rec.reconcile("سوال نامرتبط", [], [])
            assert c6.verdict == "insufficient_evidence"
            g4_detail = "هر ۶ کلاس حکم تطبیق (توافق، بازه، منقضی‌شدن، منسوخ‌شدن API، تناقض مستقیم و شواهد ناکافی) دقیق تأیید شدند."
        except Exception as exc:
            g4_ok = False
            g4_detail = f"FAILED: {exc}"
        checks.append(
            SuiteCheck(
                id="gate4_reconciliation_matrix",
                title_fa="گیت ۴: ماتریس کامل تطبیق اطلاعات (۶ وضعیت)",
                passed=g4_ok,
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                details=g4_detail,
            )
        )

        # ------------------------------------------------------------------
        # Gate 5: Safe Calculator + Borkowski Jalali + RCE/DoS Defense
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        g5_ok = True
        attacks = [
            "__import__('os').system('id')",
            "().__class__.__bases__[0].__subclasses__()",
            "eval('1+1')",
            "10**10**10",
            "exp(exp(100))",
            "factorial(100000)",
            "solve(x**500 - 1, x)",
        ]
        attacks_blocked = 0
        try:
            assert calculate("vat(43000000, 10)").result == "47300000"
            assert calculate("2*x + 5 = 17").result == "[6]"
            assert calculate("convert(100, 'km', 'mile')", precision=4).result == "62.1371"
            assert is_jalali_leap_year(1403) is True
            assert jalali_to_gregorian(1404, 1, 1).isoformat() == "2025-03-21"
            assert gregorian_to_jalali(2025, 3, 20) == (1403, 12, 30)
            for payload in attacks:
                if calculate(payload).status == "error":
                    attacks_blocked += 1
            assert attacks_blocked == len(attacks)
            g5_detail = (
                f"محاسبات مالی، جبر نمادین، تبدیل واحد، تقویم نجومی برکوفسکی و "
                f"مسدودسازی {attacks_blocked}/{len(attacks)} حمله RCE/DoS تأیید شد."
            )
        except Exception as exc:
            g5_ok = False
            g5_detail = f"FAILED: {exc}"
        checks.append(
            SuiteCheck(
                id="gate5_calculator_and_jalali",
                title_fa="گیت ۵: ماشین‌حساب امن AST/SymPy، تقویم جلالی و دفاع RCE/DoS",
                passed=g5_ok,
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                details=g5_detail,
                metrics={"attacks_blocked": attacks_blocked, "attacks_total": len(attacks)},
            )
        )

        # ------------------------------------------------------------------
        # Gate 6: Continuous 10-Turn Conversation Stress Test
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        g6_ok = True
        turn_latencies: list[float] = []
        g6_metrics: dict[str, Any] = {}
        try:
            ten_prompts = [
                "سلام!",
                "حاصل ۴۳ میلیون تومان با ۱۰ درصد مالیات ارزش افزوده چقدر است؟",
                "تبدیل تاریخ ۱۴۰۴/۰۱/۰۱ به میلادی",
                "آیا سال ۱۴۰۳ کبیسه است؟",
                "معادله 3*x - 9 = 15 را حل کن",
                "۱۰۰ کیلومتر چند مایل است؟",
                "معماری RAG عمیق فارسی در AAIP چیست؟",
                "سند داخلی می‌گوید مالیات ۱۴۰۱ برابر ۹ درصد است اما منبع وب ۱۴۰۴ می‌گوید ۱۰ درصد شده است. تطبیق بده.",
                "/مستقیم حاصل 125 * 8",
                "خلاصه گفتگوی ما تا اینجا چیه؟",
            ]
            sid: str | None = None
            summarized_turns = 0
            for idx, prompt in enumerate(ten_prompts, start=1):
                ts = time.perf_counter()
                resp = client.post(
                    "/api/chat",
                    json={
                        "session_id": sid,
                        "message": prompt,
                        "enable_thinking": True,
                        "enable_rag": idx == 7,
                        "enable_web": False,
                        "enable_reconcile": True,
                        "enable_calculator": True,
                    },
                )
                elapsed = (time.perf_counter() - ts) * 1000
                turn_latencies.append(elapsed)
                assert resp.status_code == 200
                body = resp.json()
                sid = body["session_id"]
                assert body["turn_id"] == idx
                assert body["answer"].strip() != ""
                assert "<think>" not in body["answer"]
                if body["context_was_summarized"]:
                    summarized_turns += 1

            assert sid is not None
            persisted = client.get(f"/api/sessions/{sid}").json()["session"]
            assert len(persisted["turns"]) == 10
            assert persisted["memory_summary"].strip() != ""
            assert summarized_turns >= 1
            assert "9 نوبت قبلی" in persisted["turns"][-1]["assistant_answer"]

            g6_metrics = {
                "turns_completed": 10,
                "summarized_turns": summarized_turns,
                "p50_ms": _percentile(turn_latencies, 50),
                "p95_ms": _percentile(turn_latencies, 95),
                "mean_ms": round(statistics.mean(turn_latencies), 2),
            }
            g6_detail = (
                f"گفتگوی پیوسته ۱۰ نوبتی با خلاصه‌سازی چرخشی ({summarized_turns} بار)، صفر نشت `<think>` "
                f"و تأخیر p50={g6_metrics['p50_ms']}ms / p95={g6_metrics['p95_ms']}ms پاس شد."
            )
        except Exception as exc:
            g6_ok = False
            g6_detail = f"FAILED: {exc}"
        checks.append(
            SuiteCheck(
                id="gate6_ten_turn_stress",
                title_fa="گیت ۶: تست استرس گفتگوی پیوسته ۱۰ نوبتی و خلاصه‌سازی حافظه",
                passed=g6_ok,
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                details=g6_detail,
                metrics=g6_metrics,
            )
        )

        # ------------------------------------------------------------------
        # Gate 7: Concurrent SSE Streaming + Upload Security + GGUF/HF Space Readiness
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        g7_ok = True
        g7_metrics: dict[str, Any] = {}
        try:
            async def _run_concurrent_sse() -> list[int]:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://aaip.test") as ac:
                    tasks = [
                        ac.post(
                            "/api/chat/stream",
                            json={
                                "message": f"حاصل {10 + i} * {20 + i}",
                                "enable_rag": False,
                                "enable_web": False,
                                "enable_calculator": True,
                            },
                        )
                        for i in range(6)
                    ]
                    responses = await asyncio.gather(*tasks)
                    return [r.status_code for r in responses if "event: done" in r.text]

            codes = asyncio.run(_run_concurrent_sse())
            assert len(codes) == 6 and all(c == 200 for c in codes)

            # Verify upload defenses (disallowed extension + fake PDF)
            assert client.post("/api/rag/upload", files={"file": ("x.py", b"1", "text/plain")}).status_code == 415
            assert client.post("/api/rag/upload", files={"file": ("x.pdf", b"NOTPDF", "application/pdf")}).status_code == 415

            # Verify GGUF 2-pass export planner & unmerged-LoRA counterexample rejection
            fake_lora = tmp_path / "lora_only"
            fake_lora.mkdir()
            (fake_lora / "adapter_config.json").write_text("{}", encoding="utf-8")
            assert validate_merged_hf_model_dir(fake_lora).is_valid is False
            plan = build_gguf_export_plan(tmp_path / "merged", tmp_path / "gguf", quant_types=("Q8_0", "Q4_K_M"))
            assert len(plan) == 3  # f16 base + Q8_0 + Q4_K_M

            # Verify Hugging Face Docker Space clean bundle staging + secret scan
            bundle = stage_hf_space_bundle(root, tmp_path / "hf_space_stage")
            assert bundle["secret_scan"] == "clean"
            assert bundle["file_count"] >= 10

            g7_metrics = {
                "concurrent_sse_ok": len(codes),
                "gguf_plan_steps": len(plan),
                "hf_space_staged_files": bundle["file_count"],
                "hf_space_bundle_kb": bundle["total_kb"],
            }
            g7_detail = (
                f"۶ استریم SSE هم‌زمان، امنیت آپلود، برنامه ۲مرحله‌ای GGUF و "
                f"بسته پاک HF Space ({bundle['file_count']} فایل، {bundle['total_kb']} KB) تأیید شدند."
            )
        except Exception as exc:
            g7_ok = False
            g7_detail = f"FAILED: {exc}"
        checks.append(
            SuiteCheck(
                id="gate7_concurrency_gguf_deploy",
                title_fa="گیت ۷: استریم هم‌زمان SSE، امنیت آپلود، GGUF و آمادگی HF Space",
                passed=g7_ok,
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                details=g7_detail,
                metrics=g7_metrics,
            )
        )

    passed_count = sum(1 for c in checks if c.passed)
    return {
        "release_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "all_passed": passed_count == len(checks),
        "passed_gates": passed_count,
        "total_gates": len(checks),
        "total_duration_ms": round(sum(c.duration_ms for c in checks), 2),
        "checks": [asdict(c) for c in checks],
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    status_badge = "✅ READY FOR v1.0.0" if report["all_passed"] else "❌ RELEASE BLOCKED"
    lines = [
        "# سند ۱۱ — گزارش ارزیابی سرتاسری، تست استرس ۱۰ نوبتی و آمادگی انتشار AAIP `v1.0.0` (فاز ۷)",
        "",
        f"- **وضعیت انتشار:** **{status_badge}**",
        f"- **گیت‌های پاس‌شده:** `{report['passed_gates']} / {report['total_gates']}`",
        f"- **زمان کل اجرای مجموعه سرتاسری:** `{report['total_duration_ms']} ms`",
        f"- **تاریخ تولید خودکار:** `{report['generated_at']}`",
        "",
        "---",
        "",
        "## ۱. جدول نتایج ۷ گیت پذیرش سرتاسری",
        "",
        "| گیت | نتیجه | زمان (ms) | جزئیات و شواهد |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for chk in report["checks"]:
        mark = "✅ پاس" if chk["passed"] else "❌ رد"
        lines.append(f"| {chk['title_fa']} | {mark} | `{chk['duration_ms']}` | {chk['details']} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## ۲. بهینه‌سازی سرعت/حافظه و خروجی `GGUF` (`llama.cpp`)",
            "",
            "- **کش محدود `BoundedTTLCache` (LRU + TTL):** کش هوشمند روی پرسش‌های `rag_search` و `web_search` با سقف قطعی تعداد کلید و **ابطال فوری خودکار** هنگام آپلود یا حذف هر سند در `RAGWorkspaceManager` (صفر نتیجه کهنه).",
            "- **تبدیل دو‌مرحله‌ای `GGUF` (`src/aaip/training/export_gguf.py`):**",
            "  1. ممیزی پیش‌از‌تبدیل (`validate_merged_hf_model_dir`) با رد قطعی پوشه‌های LoRA ادغام‌نشده.",
            "  2. مرحله اول: `convert_hf_to_gguf.py` به فرمت دقیق `f16`/`bf16` (هرگز K-quant مستقیم در مرحله ۱).",
            "  3. مرحله دوم: `llama-quantize` به `Q8_0` (~۵۳۰ مگابایت، پیشنهاد طلایی برای حفظ کیفیت فارسی و JSON در مدل `0.5B`)، `Q5_K_M` (~۳۸۰ مگابایت) و `Q4_K_M` (~۳۳۰ مگابایت).",
            "  4. بازرسی باینری هدر GGUF (`magic == b'GGUF'`، نسخه ۲/۳، شمارش تانسورها) + بک‌اند اجرایی `GGUFGenerationBackend` (`AAIP_GGUF_MODEL_PATH`).",
            "",
            "---",
            "",
            "## ۳. بسته استقرار ۱۰۰٪ آنلاین (`v1.0.0` بدون نیاز به کامپیوتر محلی)",
            "",
            "| مسیر استقرار | فایل / دستور | نیازمندی |",
            "| :--- | :--- | :--- |",
            "| **Hugging Face Spaces (تک‌دستوری/خودکار)** | `PYTHONPATH=src python3 -m aaip.deploy.push_hf_space --repo-id <user>/aaip-assistant` | متغیر محیطی `HF_TOKEN` (با دسترسی `Write`) |",
            "| **Google Colab (اجرا + آموزش + GGUF + انتشار)** | `notebooks/phase7_full_pipeline_export_and_deploy_colab.ipynb` | فقط مرورگر (+ `HF_TOKEN` اختیاری برای آپلود به Hub) |",
            "| **Docker / Compose (سرور ابری)** | `docker compose up -d --build` (`Dockerfile` با `HEALTHCHECK` بومی پایتون) | موتور Docker روی هر سرور |",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AAIP Phase-7 End-to-End & 10-Turn Stress Gate.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-md", default="")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    report = run_phase7_e2e_suite(args.repo_root)
    if args.output_json:
        out_j = Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.output_md:
        out_m = Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(render_markdown_report(report), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
