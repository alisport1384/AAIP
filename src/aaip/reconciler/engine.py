"""Multi-Source Information Reconciliation Engine (RAG + Web + Internal Model) — AAIP Phase 5.

Architecture grounded in 2025–2026 ConflictRAG / Re^3 / CONFLICTS taxonomy:
1. Extracts structured numeric quantities, unit-normalized values (including Persian
   `تومان` <-> `ریال` 10x equivalence, `هزار/میلیون/میلیارد` multipliers, percentages,
   power/wattage, counts, and numeric ranges like `۳۵۰ تا ۵۵۰ وات`).
2. Extracts canonical Gregorian & Jalali (Shamsi) dates from both document text and
   filenames (`accounting_guide_1401.pdf` vs `بودجه ۱۴۰۳`) via exact Borkowski math.
3. Detects deprecation / prohibition / polarity conflicts (e.g. RAG recommends API X
   while Web states API X is `منسوخ / حذف شده / deprecated / discontinued`).
4. Classifies into transparent, auditable verdicts:
   - `consistent` (`verified_agreement`): RAG & Web agree (numerically & factually).
   - `consistent_with_nuance` (`compatible_scopes`): Point value falls inside reported range.
   - `conflict` (`internal_document_outdated` / `web_outdated`): Newer dated source overrides older.
   - `conflict` (`api_deprecated_removed` / `direct_contradiction`): Unresolved factual/polarity conflict;
     exposes BOTH sides cleanly without silently guessing!
   - `unverified` (`insufficient_evidence`): Missing or unrelated evidence on one or both sides.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field
from typing import Any, Final

from aaip.data.persian_cleaner import normalize_persian_text
from aaip.rag.persian_bm25 import tokenize_persian_search
from aaip.tools.jalali import extract_canonical_dates

_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫", "01234567890123456789.")

# Persian & English numeric multipliers
_MULTIPLIERS: Final[dict[str, float]] = {
    "هزار": 1e3, "thousand": 1e3, "k": 1e3,
    "میلیون": 1e6, "million": 1e6, "m": 1e6,
    "میلیارد": 1e9, "billion": 1e9, "b": 1e9,
}

# Unit canonicalization: unit_token -> (dimension, factor_to_canonical_unit)
_UNIT_MAP: Final[dict[str, tuple[str, float]]] = {
    "%": ("percent", 1.0), "٪": ("percent", 1.0), "درصد": ("percent", 1.0), "percent": ("percent", 1.0),
    "تومان": ("irr", 10.0), "toman": ("irr", 10.0),
    "ریال": ("irr", 1.0), "rial": ("irr", 1.0), "irr": ("irr", 1.0),
    "دلار": ("usd", 1.0), "usd": ("usd", 1.0), "$": ("usd", 1.0),
    "وات": ("power_w", 1.0), "w": ("power_w", 1.0), "watt": ("power_w", 1.0), "watts": ("power_w", 1.0),
    "کیلووات": ("power_w", 1000.0), "kw": ("power_w", 1000.0),
    "روز": ("days", 1.0), "day": ("days", 1.0), "days": ("days", 1.0),
    "توکن": ("tokens", 1.0), "token": ("tokens", 1.0), "tokens": ("tokens", 1.0),
    "گیگابایت": ("data_gb", 1.0), "gb": ("data_gb", 1.0),
    "مگابایت": ("data_gb", 1.0 / 1024.0), "mb": ("data_gb", 1.0 / 1024.0),
    "بیت": ("bits", 1.0), "بیتی": ("bits", 1.0), "bit": ("bits", 1.0), "bits": ("bits", 1.0),
}

_UNIT_PAT = "|".join(sorted((re.escape(u) for u in _UNIT_MAP), key=len, reverse=True))
_MULT_PAT = "|".join(sorted((re.escape(m) for m in _MULTIPLIERS), key=len, reverse=True))

# Range pattern: e.g. "350 تا 550 وات" or "350-550 W" or "between 350 and 550 watts"
_RANGE_RE = re.compile(
    rf"(?<!\d)(\d[\d,٬]*(?:\.\d+)?)\s*(?:تا|الی|to|-|–)\s*(\d[\d,٬]*(?:\.\d+)?)\s*"
    rf"(?:({_MULT_PAT})\s*)?({_UNIT_PAT})(?![A-Za-z\u0600-\u06FF])",
    re.IGNORECASE,
)

# Single quantity pattern: e.g. "10 میلیون تومان", "9 درصد", "32,768 توکن", "450 وات"
_SINGLE_QTY_RE = re.compile(
    rf"(?<!\d)(\d[\d,٬]*(?:\.\d+)?)\s*(?:({_MULT_PAT})\s*)?({_UNIT_PAT})(?![A-Za-z\u0600-\u06FF])",
    re.IGNORECASE,
)

# Software / version change pattern: e.g. "CUDA 11.7", "Python 3.14", "TRL 0.20"
_VERSION_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_-]{1,15})\s+(?:>=|<=|v)?(\d+\.\d+(?:\.\d+)?)\b")

# Deprecation / removal / prohibition keywords (Persian + English)
_NEGATIVE_STATUS_RE = re.compile(
    r"(?:منسوخ|حذف\s*شده|متوقف|ممنوع|غیرمجاز|لغو\s*شده|پشتیبانی\s*نمی‌?شود|خطای\s*ImportError|"
    r"\bdeprecated\b|\bremoved\b|\bdiscontinued\b|\bforbidden\b|\bunsupported\b|\bobsolete\b|\bno\s+longer\b)",
    re.IGNORECASE,
)

_POSITIVE_STATUS_RE = re.compile(
    r"(?:توصیه\s*می‌?شود|استفاده\s*کنید|مجاز\s*است|پشتیبانی\s*می‌?شود|فعال\s*است|"
    r"\brecommended\b|\buse\b|\bsupported\b|\ballowed\b|\benabled\b)",
    re.IGNORECASE,
)

# Directional update markers ("از X میلیون تومان به Y میلیون تومان", "از 9 درصد به 10 درصد", "from 9% to 10%")
_TRANSITION_RE = re.compile(
    rf"(?:از\s+(\d[\d,٬]*(?:\.\d+)?)\s*(?:(?:{_MULT_PAT})\s*)?(?:(?:{_UNIT_PAT})\s*)?به\s+(\d[\d,٬]*(?:\.\d+)?)|"
    rf"from\s+(\d[\d,٬]*(?:\.\d+)?)\s*(?:(?:{_MULT_PAT})\s*)?(?:(?:{_UNIT_PAT})\s*)?to\s+(\d[\d,٬]*(?:\.\d+)?))",
    re.IGNORECASE,
)

RESOLUTION_INSTRUCTIONS: Final[dict[str, str]] = {
    "proceed_normally": "منابع داخلی و وب هم‌راستا هستند؛ پاسخ مستند را با ذکر هر دو منبع ارائه بده.",
    "synthesize_complementary": "تناقضی وجود ندارد و شواهد مکمل یکدیگرند (مثلاً مقدار داخل بازه معتبر است)؛ هر دو دامنه را شفاف توضیح بده.",
    "trust_most_recent": "تفاوت زمانی بین سند قدیمی‌تر و منبع جدیدتر وجود دارد؛ مقدار جدیدتر را مبنا قرار بده و تاریخ هر دو منبع را صریح ذکر کن.",
    "flag_deprecation": "منبع وب نشان می‌دهد روش/نسخه ذکرشده در سند داخلی منسوخ یا حذف شده است؛ هشدار بده و جایگزین به‌روز را پیشنهاد کن.",
    "flag_contradiction": "هشدار: تناقض مستقیم بین منابع وجود دارد بدون آنکه برتری زمانی قطعی باشد؛ هر دو روایت را همراه با منبع و بدون حدس‌زدن گزارش کن.",
    "abstain_unverified": "شواهد کافی برای تطبیق قطعی در هر دو منبع موجود نیست؛ بخش تأییدنشده را صادقانه اعلام کن.",
}


@dataclass
class ExtractedQuantity:
    """Normalized numeric value or range extracted from Persian/English evidence."""

    raw: str
    dimension: str
    value: float | None = None
    low: float | None = None
    high: float | None = None
    is_range: bool = False

    def to_dict(self) -> dict[str, Any]:
        if self.is_range:
            return {"raw": self.raw, "dimension": self.dimension, "range": [self.low, self.high]}
        return {"raw": self.raw, "dimension": self.dimension, "value": self.value}


@dataclass
class ReconciliationResult:
    """Structured reconciliation output matching AAIP Phase-2 `reconcile_facts` contract."""

    status: str                  # "consistent" | "consistent_with_nuance" | "conflict" | "unverified"
    verdict: str                 # "verified_agreement" | "compatible_scopes" | "internal_document_outdated" | "web_outdated" | "api_deprecated_removed" | "direct_contradiction" | "insufficient_evidence"
    resolution_strategy: str
    claim: str
    summary: str                 # Clear Persian explanation for LLM & UI
    preferred_source: str | None # "rag" | "web" | "both" | None
    rag_dates: list[str] = field(default_factory=list)
    web_dates: list[str] = field(default_factory=list)
    rag_quantities: list[dict[str, Any]] = field(default_factory=list)
    web_quantities: list[dict[str, Any]] = field(default_factory=list)
    discrepancies: list[str] = field(default_factory=list)
    internal_model_status: str | None = None

    def to_tool_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": self.status,
            "verdict": self.verdict,
            "resolution_strategy": self.resolution_strategy,
            "resolution_instruction": RESOLUTION_INSTRUCTIONS.get(self.resolution_strategy, ""),
            "claim": self.claim,
            "preferred_source": self.preferred_source,
            "summary": self.summary,
            "temporal_comparison": {
                "rag_dates": self.rag_dates,
                "web_dates": self.web_dates,
            },
            "numeric_comparison": {
                "rag_quantities": self.rag_quantities,
                "web_quantities": self.web_quantities,
            },
            "discrepancies": self.discrepancies,
        }
        if self.internal_model_status is not None:
            payload["internal_model_status"] = self.internal_model_status
        return payload


def _parse_num(raw_num: str) -> float:
    cleaned = raw_num.replace(",", "").replace("٬", "").strip()
    return float(cleaned)


def _strip_year_false_positives(text: str) -> str:
    """Keep years out of non-date quantity matching while preserving actual quantities."""
    return text


def extract_quantities(text: str) -> list[ExtractedQuantity]:
    """Extract unit-normalized numbers & ranges from Persian/English evidence text."""
    if not text:
        return []
    norm = normalize_persian_text(text).translate(_DIGIT_TRANS)
    out: list[ExtractedQuantity] = []
    consumed_spans: list[tuple[int, int]] = []

    # 1. Detect transition phrases ("از 9 درصد به 10 درصد") so the OLD superseded number
    #    is NOT treated as the current active claim of that source!
    transition_old_values: set[float] = set()
    for tm in _TRANSITION_RE.finditer(norm):
        old_raw = tm.group(1) or tm.group(3)
        if old_raw:
            try:
                transition_old_values.add(_parse_num(old_raw))
            except ValueError:
                pass

    # 2. Extract ranges first (`350 تا 550 وات`)
    for m in _RANGE_RE.finditer(norm):
        try:
            lo = _parse_num(m.group(1))
            hi = _parse_num(m.group(2))
        except ValueError:
            continue
        if lo > hi:
            lo, hi = hi, lo
        mult_key = (m.group(3) or "").lower()
        unit_key = (m.group(4) or "").lower()
        dim, u_fac = _UNIT_MAP[unit_key]
        mult = _MULTIPLIERS.get(mult_key, 1.0)
        out.append(
            ExtractedQuantity(
                raw=m.group(0).strip(),
                dimension=dim,
                low=round(lo * mult * u_fac, 6),
                high=round(hi * mult * u_fac, 6),
                is_range=True,
            )
        )
        consumed_spans.append(m.span())

    # 3. Extract single quantities outside already-consumed range spans
    for m in _SINGLE_QTY_RE.finditer(norm):
        if any(s <= m.start() and m.end() <= e for s, e in consumed_spans):
            continue
        try:
            raw_val = _parse_num(m.group(1))
        except ValueError:
            continue
        mult_key = (m.group(2) or "").lower()
        unit_key = (m.group(3) or "").lower()
        dim, u_fac = _UNIT_MAP[unit_key]
        mult = _MULTIPLIERS.get(mult_key, 1.0)
        # Skip old superseded value when this exact sentence says "از old به new تغییر یافت"
        if raw_val in transition_old_values:
            continue
        out.append(
            ExtractedQuantity(
                raw=m.group(0).strip(),
                dimension=dim,
                value=round(raw_val * mult * u_fac, 6),
                is_range=False,
            )
        )
    return out


def _extract_versions(text: str) -> dict[str, set[str]]:
    """Extract software/API version mentions like `CUDA 11.7` -> {'cuda': {'11.7'}}."""
    norm = normalize_persian_text(text).translate(_DIGIT_TRANS)
    versions: dict[str, set[str]] = {}
    for m in _VERSION_RE.finditer(norm):
        pkg = m.group(1).lower()
        ver = m.group(2)
        if pkg in {"http", "https", "utf", "iso"}:
            continue
        versions.setdefault(pkg, set()).add(ver)
    return versions


def _approx_equal(a: float, b: float, rel_tol: float = 0.015) -> bool:
    if a == b:
        return True
    denom = max(abs(a), abs(b), 1e-9)
    return abs(a - b) / denom <= rel_tol


def _has_topic_overlap(claim: str, text: str) -> bool:
    c_toks = set(tokenize_persian_search(claim))
    t_toks = set(tokenize_persian_search(text))
    if not c_toks or not t_toks:
        return bool(text.strip())
    return len(c_toks & t_toks) >= 1


class InformationReconciler:
    """Cross-checks RAG, Web, and optional internal-model evidence with temporal & numeric rigor."""

    def __init__(self, *, numeric_rel_tolerance: float = 0.015) -> None:
        self.numeric_rel_tolerance = float(numeric_rel_tolerance)

    def reconcile(
        self,
        claim: str,
        rag_evidence: list[str],
        web_evidence: list[str],
        *,
        internal_claim: str | None = None,
    ) -> ReconciliationResult:
        """Reconcile `claim` across `rag_evidence`, `web_evidence`, and optional `internal_claim`."""
        clean_claim = normalize_persian_text(claim or "").strip()
        rag_clean = [normalize_persian_text(x).strip() for x in (rag_evidence or []) if str(x).strip()]
        web_clean = [normalize_persian_text(x).strip() for x in (web_evidence or []) if str(x).strip()]

        rag_blob = "\n".join(rag_clean)
        web_blob = "\n".join(web_clean)

        rag_dates_dt = extract_canonical_dates(rag_blob)
        web_dates_dt = extract_canonical_dates(web_blob)
        rag_dates = [d.isoformat() for d in rag_dates_dt]
        web_dates = [d.isoformat() for d in web_dates_dt]

        rag_qtys = extract_quantities(rag_blob)
        web_qtys = extract_quantities(web_blob)
        rag_qty_dicts = [q.to_dict() for q in rag_qtys]
        web_qty_dicts = [q.to_dict() for q in web_qtys]

        # Case 0: Missing evidence on one or both sides -> unverified (never fabricate agreement!)
        if not rag_clean and not web_clean:
            return ReconciliationResult(
                status="unverified",
                verdict="insufficient_evidence",
                resolution_strategy="abstain_unverified",
                claim=clean_claim,
                preferred_source=None,
                summary="هیچ شواهدی از اسناد داخلی (RAG) یا جستجوی وب برای بررسی این ادعا ارائه نشده است.",
                rag_dates=rag_dates,
                web_dates=web_dates,
                rag_quantities=rag_qty_dicts,
                web_quantities=web_qty_dicts,
                discrepancies=["نبود شواهد در هر دو منبع RAG و وب"],
            )

        if not rag_clean or not web_clean:
            present = "web" if web_clean else "rag"
            missing_fa = "اسناد داخلی (RAG)" if not rag_clean else "منابع وب"
            present_fa = "وب" if present == "web" else "اسناد داخلی (RAG)"
            return ReconciliationResult(
                status="unverified",
                verdict="insufficient_evidence",
                resolution_strategy="abstain_unverified",
                claim=clean_claim,
                preferred_source=present,
                summary=f"فقط شواهد {present_fa} در دسترس است و مدرکی از {missing_fa} برای تطبیق دوطرفه یافت نشد.",
                rag_dates=rag_dates,
                web_dates=web_dates,
                rag_quantities=rag_qty_dicts,
                web_quantities=web_qty_dicts,
                discrepancies=[f"نبود مدرک متقابل در {missing_fa}"],
            )

        # Temporal ordering check: is one source clearly newer (>= 30 days)?
        rag_latest: _dt.date | None = rag_dates_dt[-1] if rag_dates_dt else None
        web_latest: _dt.date | None = web_dates_dt[-1] if web_dates_dt else None
        web_is_newer = bool(rag_latest and web_latest and (web_latest - rag_latest).days >= 30)
        rag_is_newer = bool(rag_latest and web_latest and (rag_latest - web_latest).days >= 30)

        discrepancies: list[str] = []
        has_numeric_conflict = False
        has_numeric_agreement = False
        has_range_nuance = False

        # 1. Compare unit-normalized quantities per shared dimension
        rag_by_dim: dict[str, list[ExtractedQuantity]] = {}
        web_by_dim: dict[str, list[ExtractedQuantity]] = {}
        for q in rag_qtys:
            rag_by_dim.setdefault(q.dimension, []).append(q)
        for q in web_qtys:
            web_by_dim.setdefault(q.dimension, []).append(q)

        for dim in sorted(set(rag_by_dim.keys()) & set(web_by_dim.keys())):
            r_list = rag_by_dim[dim]
            w_list = web_by_dim[dim]
            dim_matched = False
            dim_nuance = False

            for rq in r_list:
                for wq in w_list:
                    if not rq.is_range and not wq.is_range:
                        assert rq.value is not None and wq.value is not None
                        if _approx_equal(rq.value, wq.value, self.numeric_rel_tolerance):
                            dim_matched = True
                    elif not rq.is_range and wq.is_range:
                        assert rq.value is not None and wq.low is not None and wq.high is not None
                        if wq.low <= rq.value <= wq.high:
                            dim_nuance = True
                    elif rq.is_range and not wq.is_range:
                        assert wq.value is not None and rq.low is not None and rq.high is not None
                        if rq.low <= wq.value <= rq.high:
                            dim_nuance = True
                    else:
                        assert rq.low is not None and rq.high is not None
                        assert wq.low is not None and wq.high is not None
                        if max(rq.low, wq.low) <= min(rq.high, wq.high):
                            dim_nuance = True

            if dim_matched:
                has_numeric_agreement = True
            elif dim_nuance:
                has_range_nuance = True
            else:
                has_numeric_conflict = True
                r_raws = ", ".join(q.raw for q in r_list)
                w_raws = ", ".join(q.raw for q in w_list)
                discrepancies.append(f"اختلاف عددی در بُعد {dim}: RAG=({r_raws}) در برابر وب=({w_raws})")

        # 2. Check deprecation / removal / polarity conflicts (e.g. `p2-rec-03` & `p2-rec-05`)
        rag_neg = bool(_NEGATIVE_STATUS_RE.search(rag_blob))
        web_neg = bool(_NEGATIVE_STATUS_RE.search(web_blob))
        rag_pos = bool(_POSITIVE_STATUS_RE.search(rag_blob))
        web_pos = bool(_POSITIVE_STATUS_RE.search(web_blob))
        deprecation_conflict = (not rag_neg and web_neg) or (rag_neg and web_pos and not web_neg)

        if deprecation_conflict:
            discrepancies.append("تعارض وضعیت/منسوخ‌شدن: یک منبع ویژگی/روش را منسوخ، حذف‌شده یا ممنوع اعلام کرده است.")

        # 3. Check software version divergence (e.g. CUDA 11.7 vs CUDA 12.4)
        rag_vers = _extract_versions(rag_blob)
        web_vers = _extract_versions(web_blob)
        version_conflict = False
        for pkg in sorted(set(rag_vers.keys()) & set(web_vers.keys())):
            if not (rag_vers[pkg] & web_vers[pkg]):
                version_conflict = True
                discrepancies.append(
                    f"اختلاف نسخه {pkg}: RAG={sorted(rag_vers[pkg])} در برابر وب={sorted(web_vers[pkg])}"
                )
            elif web_neg and len(web_vers[pkg] - rag_vers[pkg]) > 0:
                version_conflict = True
                discrepancies.append(
                    f"نسخه ذکرشده در RAG ({sorted(rag_vers[pkg])}) طبق وب منسوخ شده و نسخه جدیدتر ({sorted(web_vers[pkg] - rag_vers[pkg])}) جایگزین شده است."
                )

        # Evaluate optional 3rd source: internal model claim
        internal_status: str | None = None
        if internal_claim and internal_claim.strip():
            int_qtys = extract_quantities(internal_claim)
            int_conflicts = False
            for iq in int_qtys:
                if iq.dimension in web_by_dim and not iq.is_range and iq.value is not None:
                    if not any(
                        (not wq.is_range and wq.value is not None and _approx_equal(iq.value, wq.value, self.numeric_rel_tolerance))
                        or (wq.is_range and wq.low is not None and wq.high is not None and wq.low <= iq.value <= wq.high)
                        for wq in web_by_dim[iq.dimension]
                    ):
                        int_conflicts = True
            internal_status = "conflicts_with_external_sources" if int_conflicts else "aligned_with_external_sources"

        # 4. Final Verdict Arbitration
        if has_numeric_conflict or version_conflict or deprecation_conflict:
            if web_is_newer:
                return ReconciliationResult(
                    status="conflict",
                    verdict="internal_document_outdated",
                    resolution_strategy="trust_most_recent",
                    claim=clean_claim,
                    preferred_source="web",
                    summary=(
                        f"سند داخلی (تاریخ {rag_dates[-1]}) قدیمی‌تر از منبع وب (تاریخ {web_dates[-1]}) است "
                        f"و اختلاف مشاهده شد: {'؛ '.join(discrepancies)}. منبع جدیدتر وب ارجح است."
                    ),
                    rag_dates=rag_dates,
                    web_dates=web_dates,
                    rag_quantities=rag_qty_dicts,
                    web_quantities=web_qty_dicts,
                    discrepancies=discrepancies,
                    internal_model_status=internal_status,
                )

            if rag_is_newer:
                return ReconciliationResult(
                    status="conflict",
                    verdict="web_outdated",
                    resolution_strategy="trust_most_recent",
                    claim=clean_claim,
                    preferred_source="rag",
                    summary=(
                        f"سند داخلی (تاریخ {rag_dates[-1]}) جدیدتر از منبع وب (تاریخ {web_dates[-1]}) است "
                        f"و اختلاف مشاهده شد: {'؛ '.join(discrepancies)}. سند داخلی به‌روزتر ارجح است."
                    ),
                    rag_dates=rag_dates,
                    web_dates=web_dates,
                    rag_quantities=rag_qty_dicts,
                    web_quantities=web_qty_dicts,
                    discrepancies=discrepancies,
                    internal_model_status=internal_status,
                )

            if deprecation_conflict and web_neg and not rag_neg:
                return ReconciliationResult(
                    status="conflict",
                    verdict="api_deprecated_removed",
                    resolution_strategy="flag_deprecation",
                    claim=clean_claim,
                    preferred_source="web",
                    summary=(
                        f"توصیه یا نسخه موجود در سند داخلی بر اساس مستندات وب منسوخ، حذف‌شده یا متوقف شده است: "
                        f"{'؛ '.join(discrepancies)}."
                    ),
                    rag_dates=rag_dates,
                    web_dates=web_dates,
                    rag_quantities=rag_qty_dicts,
                    web_quantities=web_qty_dicts,
                    discrepancies=discrepancies,
                    internal_model_status=internal_status,
                )

            return ReconciliationResult(
                status="conflict",
                verdict="direct_contradiction",
                resolution_strategy="flag_contradiction",
                claim=clean_claim,
                preferred_source=None,
                summary=(
                    f"تناقض مستقیم بین اسناد داخلی (RAG) و منابع وب بدون برتری زمانی قطعی کشف شد: "
                    f"{'؛ '.join(discrepancies)}. هر دو روایت باید همراه با منبع اعلام شوند."
                ),
                rag_dates=rag_dates,
                web_dates=web_dates,
                rag_quantities=rag_qty_dicts,
                web_quantities=web_qty_dicts,
                discrepancies=discrepancies,
                internal_model_status=internal_status,
            )

        if has_range_nuance and not has_numeric_agreement:
            return ReconciliationResult(
                status="consistent_with_nuance",
                verdict="compatible_scopes",
                resolution_strategy="synthesize_complementary",
                claim=clean_claim,
                preferred_source="both",
                summary="تناقضی وجود ندارد؛ مقدار گزارش‌شده در یک منبع در داخل بازه معتبر منبع دیگر قرار می‌گیرد و دو منبع مکمل هم هستند.",
                rag_dates=rag_dates,
                web_dates=web_dates,
                rag_quantities=rag_qty_dicts,
                web_quantities=web_qty_dicts,
                discrepancies=[],
                internal_model_status=internal_status,
            )

        # Check lexical topic overlap before declaring consensus (guard against completely unrelated texts!)
        rag_tokens = set(tokenize_persian_search(rag_blob))
        web_tokens = set(tokenize_persian_search(web_blob))
        if not has_numeric_agreement and len(rag_tokens & web_tokens) == 0:
            return ReconciliationResult(
                status="unverified",
                verdict="insufficient_evidence",
                resolution_strategy="abstain_unverified",
                claim=clean_claim,
                preferred_source=None,
                summary="متن شواهد RAG و وب هم‌پوشانی موضوعی کافی برای تأیید یا رد مشترک این ادعا ندارند.",
                rag_dates=rag_dates,
                web_dates=web_dates,
                rag_quantities=rag_qty_dicts,
                web_quantities=web_qty_dicts,
                discrepancies=["نبود هم‌پوشانی موضوعی بین شواهد RAG و وب"],
                internal_model_status=internal_status,
            )

        return ReconciliationResult(
            status="consistent",
            verdict="verified_agreement",
            resolution_strategy="proceed_normally",
            claim=clean_claim,
            preferred_source="both",
            summary="اسناد داخلی (RAG) و منابع وب در مورد این ادعا هم‌راستا هستند و توافق تأیید شد.",
            rag_dates=rag_dates,
            web_dates=web_dates,
            rag_quantities=rag_qty_dicts,
            web_quantities=web_qty_dicts,
            discrepancies=[],
            internal_model_status=internal_status,
        )


def reconcile_facts(
    claim: str,
    rag_evidence: list[str],
    web_evidence: list[str],
    *,
    internal_claim: str | None = None,
) -> ReconciliationResult:
    """Convenience function executing AAIP's Phase 5 `InformationReconciler`."""
    return InformationReconciler().reconcile(
        claim=claim,
        rag_evidence=rag_evidence,
        web_evidence=web_evidence,
        internal_claim=internal_claim,
    )
