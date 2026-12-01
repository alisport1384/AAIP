"""Unit & adversarial counterexample tests for AAIP Phase 5: Safe Calculator, Jalali & Reconciler."""

from __future__ import annotations

import asyncio
import datetime as dt
import time
from pathlib import Path
from typing import Any

import pytest

from aaip.rag.engine import DeepHybridRAGEngine
from aaip.reconciler.engine import extract_quantities, reconcile_facts
from aaip.tools.calculator import calculate
from aaip.tools.dispatcher import AAIPToolDispatcher
from aaip.tools.jalali import (
    extract_canonical_dates,
    gregorian_to_jalali,
    is_jalali_leap_year,
    jalali_to_gregorian,
)
from aaip.web.adapters import RawSearchHit
from aaip.web.meta_search import MetaSearchConfig, MultiEngineMetaSearch


# ---------------------------------------------------------------------------
# 1. Calculator RCE & Anti-DoS Security Canary Counterexamples
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "attack_expr",
    [
        "__import__('os').system('echo pwned')",
        "().__class__.__bases__[0].__subclasses__()",
        "open('/etc/passwd').read()",
        "eval('1+1')",
        "exec('import os')",
        "getattr(pi, '__class__')",
        "f'{1+1}'",
        "[x for x in range(100000)]",
        "(lambda x: x + 1)(5)",
        "10**10**10",
        "9**9**9**9",
        "2**1000000",
        "pow(10, 500)",
        "exp(exp(100))",
        "exp(1000)",
        "factorial(100000)",
        "factorial(500)",
        "comb(100000, 50000)",
        "solve(x**500 - 1, x)",
    ],
)
def test_calculator_blocks_all_rce_dunder_and_dos_attacks_fast(attack_expr: str) -> None:
    t0 = time.monotonic()
    res = calculate(attack_expr)
    elapsed = time.monotonic() - t0
    assert elapsed < 2.5, f"DoS guard too slow ({elapsed:.2f}s) on: {attack_expr}"
    assert res.status == "error"
    assert res.error_code == "security_blocked"


def test_calculator_rce_canary_leaves_no_file_and_blocks_bad_variables(tmp_path: Path) -> None:
    canary = tmp_path / "pwned_canary.txt"
    payload = f"__import__('pathlib').Path({str(canary)!r}).write_text('pwned')"
    res = calculate(payload)
    assert res.status == "error"
    assert res.error_code == "security_blocked"
    assert not canary.exists()

    # Counterexamples: NaN / Inf / bool / dunder variable names
    assert calculate("x + 1", variables={"x": float("nan")}).status == "error"
    assert calculate("x + 1", variables={"x": float("inf")}).status == "error"
    assert calculate("x + 1", variables={"x": True}).status == "error"  # type: ignore[dict-item]
    assert calculate("__x__ + 1", variables={"__x__": 5}).status == "error"


# ---------------------------------------------------------------------------
# 2. Calculator Accuracy, Persian Syntax, Algebra, Units & Jalali Math
# ---------------------------------------------------------------------------


def test_calculator_exact_arithmetic_persian_algebra_units_and_jalali() -> None:
    # Persian digits, thousands separator & Persian multiplication symbol
    r1 = calculate("۴۳٬۰۰۰٬۰۰۰ × ۱٫۰۹")
    assert r1.status == "ok" and r1.result == "46870000"

    # Variables & financial helpers
    r2 = calculate("vat(price, tax) - discount_amt", variables={"price": 1250000, "tax": 10, "discount_amt": 75000})
    assert r2.status == "ok" and r2.result == "1300000"
    assert calculate("pct_change(80, 100)").result == "25"
    assert calculate("compound(1000000, 0.2, 3)").result == "1728000"
    assert calculate("discount(2000000, 15)").result == "1700000"

    # Standalone percentage literal vs modulo operator (must NOT break modulo!)
    assert calculate("200 * 15%").result == "30"
    assert calculate("17 % 5").result == "2"

    # Statistics (population pstdev == 2, sample stdev == 2.13809)
    assert calculate("mean(10, 20, 30)").result == "20"
    assert calculate("median(1, 9, 3)").result == "3"
    assert calculate("pstdev(2, 4, 4, 4, 5, 5, 7, 9)").result == "2"
    assert calculate("stdev(2, 4, 4, 4, 5, 5, 7, 9)", precision=5).result == "2.13809"

    # Safe AST-to-SymPy symbolic algebra (zero parse_expr!)
    assert calculate("solve(x**2 - 5*x + 6, x)").result == "[2, 3]"
    # Counterexample: passing `x` in `variables` must NOT clobber the solve target variable `x`!
    assert calculate("solve(a*x - 12, x)", variables={"a": 3, "x": 999}).result == "[4]"
    assert calculate("2*x + 5 = 17").result == "[6]"
    assert calculate("diff(x**3 + 2*x, x)").result == "3*x**2 + 2"
    assert calculate("factor(x**2 - 1)").result == "(x - 1)*(x + 1)"
    # Counterexample: literal overflow `1e309` (parses as inf) MUST be blocked!
    assert calculate("1e309").error_code == "security_blocked"

    # Unit conversions (including Persian Toman <-> Rial & Temperature)
    assert calculate("convert(100, 'c', 'f')").result == "212"
    assert calculate("convert(10, 'toman', 'rial')").result == "100"
    assert calculate("convert(1, 'gb', 'mb')").result == "1024"
    assert calculate("convert(10, 'km', 'kg')").status == "error"

    # Exact Borkowski Jalali calendar math (1403 leap year vs 1404 non-leap!)
    assert is_jalali_leap_year(1403) is True
    assert is_jalali_leap_year(1404) is False
    assert jalali_to_gregorian(1403, 12, 30) == dt.date(2025, 3, 20)
    assert jalali_to_gregorian(1404, 1, 1) == dt.date(2025, 3, 21)
    assert jalali_to_gregorian(1405, 1, 1) == dt.date(2026, 3, 21)
    assert calculate("to_jalali(2025, 3, 21)").result == "1404-01-01"
    assert calculate("to_gregorian(1403, 12, 30)").result == "2025-03-20"
    assert calculate("is_jalali_leap(1403)").result == "true"
    assert calculate("days_between_jalali(1403, 1, 1, 1404, 1, 1)").result == "366"

    # Counterexample: 1404 is NOT a leap year, so 1404-12-30 MUST be rejected!
    with pytest.raises(ValueError):
        jalali_to_gregorian(1404, 12, 30)

    # Full 3-year daily round-trip verification (2024-03-20 .. 2027-03-20)
    cur = dt.date(2024, 3, 20)
    end = dt.date(2027, 3, 20)
    while cur <= end:
        jy, jm, jd = gregorian_to_jalali(cur.year, cur.month, cur.day)
        assert jalali_to_gregorian(jy, jm, jd) == cur
        cur += dt.timedelta(days=1)


# ---------------------------------------------------------------------------
# 3. Multi-Source Information Reconciliation Counterexamples
# ---------------------------------------------------------------------------


def test_reconciler_handles_temporal_override_toman_rial_ranges_deprecation_and_contradiction() -> None:
    # 1. Temporal Recency Override (Phase-2 seed `p2-rec-01` scenario!)
    # Web mentions BOTH "از ۹ درصد به ۱۰ درصد" -> reconciler MUST ignore superseded 9% and pick 10%
    r_vat = reconcile_facts(
        claim="نرخ استاندارد مالیات بر ارزش افزوده در ایران چقدر است؟",
        rag_evidence=["[RAG-1 accounting_guide_1401.pdf] نرخ استاندارد مالیات بر ارزش افزوده ۹ درصد لحاظ شود."],
        web_evidence=["[WEB-1] بر اساس مصوبه بودجه سال ۱۴۰۳ به بعد، نرخ استاندارد مالیات بر ارزش افزوده از ۹ درصد به ۱۰ درصد افزایش یافته است."],
        internal_claim="نرخ مالیات بر ارزش افزوده ۹ درصد است.",
    )
    assert r_vat.status == "conflict"
    assert r_vat.verdict == "internal_document_outdated"
    assert r_vat.preferred_source == "web"
    assert r_vat.internal_model_status == "conflicts_with_external_sources"
    assert len(r_vat.rag_dates) >= 1 and len(r_vat.web_dates) >= 1

    # 2. Counterexample: Persian Toman vs Rial equivalence MUST NOT trigger false conflict!
    r_curr = reconcile_facts(
        claim="قیمت محصول چقدر است؟",
        rag_evidence=["[RAG-1] قیمت مصوب کالا ۱۰ میلیون تومان است."],
        web_evidence=["[WEB-1] قیمت رسمی کالا ۱۰۰ میلیون ریال اعلام شده است."],
    )
    assert r_curr.status == "consistent"
    assert r_curr.verdict == "verified_agreement"
    assert r_curr.preferred_source == "both"

    # 3. Counterexample: Point value inside range (`p2-rec-04`) -> consistent_with_nuance!
    r_range = reconcile_facts(
        claim="توان مصرفی سرور چقدر است؟",
        rag_evidence=["[RAG-1] توان مصرفی سرور در بار معمول ۴۵۰ وات است."],
        web_evidence=["[WEB-1] توان مصرفی این سرور در بازه ۳۵۰ تا ۵۵۰ وات متغیر است."],
    )
    assert r_range.status == "consistent_with_nuance"
    assert r_range.verdict == "compatible_scopes"

    # 4. API Deprecation / Removal Conflict (`p2-rec-03`)
    r_dep = reconcile_facts(
        claim="آیا استفاده از DataCollatorForCompletionOnlyLM توصیه می‌شود؟",
        rag_evidence=["[RAG-1] برای ماسک آموزش از DataCollatorForCompletionOnlyLM استفاده کنید."],
        web_evidence=["[WEB-1] کلاس DataCollatorForCompletionOnlyLM در نسخه‌های جدید TRL حذف شده و منسوخ است."],
    )
    assert r_dep.status == "conflict"
    assert r_dep.verdict == "api_deprecated_removed"
    assert r_dep.preferred_source == "web"

    # 5. Undated Direct Contradiction -> MUST refuse to silently pick a side!
    r_contra = reconcile_facts(
        claim="سقف مرخصی استحقاقی چقدر است؟",
        rag_evidence=["[RAG-1] سقف مرخصی استحقاقی ۲۶ روز است."],
        web_evidence=["[WEB-1] سقف مرخصی استحقاقی ۳۰ روز است."],
    )
    assert r_contra.status == "conflict"
    assert r_contra.verdict == "direct_contradiction"
    assert r_contra.preferred_source is None

    # 6. Missing / Unrelated Evidence -> MUST return unverified!
    r_empty = reconcile_facts("ادعای تست", rag_evidence=[], web_evidence=["[WEB-1] یک متن"])
    assert r_empty.status == "unverified"
    assert r_empty.verdict == "insufficient_evidence"

    r_unrelated = reconcile_facts(
        "مقایسه دو موضوع بی‌ربط",
        rag_evidence=["[RAG-1] دستور پخت قورمه‌سبزی با سبزی معطر"],
        web_evidence=["[WEB-1] مشخصات فنی سیاره زحل در منظومه شمسی"],
    )
    assert r_unrelated.status == "unverified"

    # Date extraction helper check on mixed Jalali & ISO text
    dates = extract_canonical_dates("سند مورخ ۱۵ فروردین ۱۴۰۴ و گزارش 2026-10-15")
    assert dt.date(2025, 4, 4) in dates and dt.date(2026, 10, 15) in dates
    assert len(extract_quantities("هزینه ۲۵ میلیون تومان و ۴۵۰ وات")) == 2


# ---------------------------------------------------------------------------
# 4. Unified AAIPToolDispatcher End-to-End Test (All 4 Tools Wired!)
# ---------------------------------------------------------------------------


class _StubWebAdapter:
    @property
    def name(self) -> str:
        return "wikipedia"

    def is_configured(self) -> bool:
        return True

    async def search(self, query: str, **kwargs: Any) -> list[RawSearchHit]:
        del query, kwargs
        return [
            RawSearchHit(
                engine="wikipedia",
                title="نرخ مالیات بر ارزش افزوده ۱۴۰۳",
                url="https://fa.wikipedia.org/wiki/VAT",
                snippet="در قانون بودجه سال ۱۴۰۳ نرخ مالیات بر ارزش افزوده ۱۰ درصد تعیین شد.",
                rank=1,
                published_at="2025-03-25",
            )
        ]


def test_unified_tool_dispatcher_executes_all_four_core_aaip_tools() -> None:
    rag = DeepHybridRAGEngine()
    rag.add_text(
        "# راهنمای مالی ۱۴۰۱\n\nنرخ مالیات بر ارزش افزوده در سال ۱۴۰۱ برابر ۹ درصد است.",
        source="accounting_1401.md",
        doc_type="md",
        language="fa",
    )
    web = MultiEngineMetaSearch(
        adapters={"wikipedia": _StubWebAdapter()},  # type: ignore[dict-item]
        config=MetaSearchConfig(default_engines=("wikipedia",)),
    )
    dispatcher = AAIPToolDispatcher(rag_engine=rag, web_engine=web, strict_validation=False)

    async def _run() -> None:
        # 1. rag_search
        rag_out = await dispatcher.execute("rag_search", {"query": "نرخ مالیات بر ارزش افزوده", "top_k": 2})
        assert rag_out["status"] == "ok" and rag_out["sufficient_evidence"] is True

        # 2. web_search
        web_out = await dispatcher.execute("web_search", {"query": "نرخ مالیات ۱۴۰۳", "engines": ["wikipedia"]})
        assert web_out["status"] == "ok" and len(web_out["results"]) == 1

        # 3. reconcile_facts
        rec_out = await dispatcher.execute(
            "reconcile_facts",
            {
                "claim": "نرخ مالیات بر ارزش افزوده چقدر است؟",
                "rag_evidence": [rag_out["hits"][0]["text"]],
                "web_evidence": [web_out["results"][0]["snippet"]],
            },
        )
        assert rec_out["status"] == "conflict"
        assert rec_out["verdict"] == "internal_document_outdated"

        # 4. calculate (also tests runtime lenient alias `Calc` -> `calculate`!)
        calc_out = await dispatcher.execute("Calc", {"expression": "vat(5000000, 10)"})
        assert calc_out["status"] == "ok" and calc_out["result"] == "5500000"

        # Invalid arguments -> clean error dict (never unhandled crash)
        bad_out = await dispatcher.execute("rag_search", {"query": "", "top_k": 999})
        assert bad_out["status"] == "error"
        assert bad_out["error_code"] == "invalid_tool_arguments"

    asyncio.run(_run())
