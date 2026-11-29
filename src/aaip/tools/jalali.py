"""Exact astronomical Persian (Jalali / Shamsi / Solar Hijri) <-> Gregorian calendar math.

Based on Kazimierz M. Borkowski (1996) equinox break table (`jalali-js` / `jalcal`),
accurately handling Persian leap years (including 1403 leap year: 1403-12-30 == 2025-03-20,
Nowruz 1404 == 2025-03-21, Nowruz 1405 == 2026-03-21) with zero external dependencies.

Also provides Persian + Gregorian date extraction for Phase 5 temporal reconciliation.
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Final

# Borkowski's official break points where the 33-year leap cycle shifts
_JALALI_BREAKS: Final[tuple[int, ...]] = (
    -61, 9, 38, 199, 426, 686, 756, 818, 1111, 1181,
    1210, 1635, 2060, 2097, 2192, 2262, 2324, 2394, 2456, 3178,
)

JALALI_MONTH_NAMES: Final[dict[str, int]] = {
    "فروردین": 1, "farvardin": 1,
    "اردیبهشت": 2, "ordibehesht": 2,
    "خرداد": 3, "khordad": 3,
    "تیر": 4, "tir": 4,
    "مرداد": 5, "امرداد": 5, "mordad": 5, "amordad": 5,
    "شهریور": 6, "shahrivar": 6,
    "مهر": 7, "mehr": 7,
    "آبان": 8, "ابان": 8, "aban": 8,
    "آذر": 9, "اذر": 9, "azar": 9,
    "دی": 10, "dey": 10,
    "بهمن": 11, "bahman": 11,
    "اسفند": 12, "esfand": 12,
}

_PERSIAN_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def _div(a: int, b: int) -> int:
    return int(a / b)


def _jalali_cal(jy: int) -> tuple[int, int, int]:
    """Return `(leap_status, gregorian_year, march_day_of_nowruz)` for Jalali year `jy`.

    `leap_status == 0` means `jy` IS a 366-day leap year.
    """
    bl = len(_JALALI_BREAKS)
    gy = jy + 621
    leap_j = -14
    jp = _JALALI_BREAKS[0]
    if jy < jp or jy >= _JALALI_BREAKS[-1]:
        raise ValueError(f"Jalali year out of supported range ({jp}..{_JALALI_BREAKS[-1] - 1}): {jy}")

    jump = 0
    for i in range(1, bl):
        jm = _JALALI_BREAKS[i]
        jump = jm - jp
        if jy < jm:
            break
        leap_j = leap_j + _div(jump, 33) * 8 + _div((jump % 33), 4)
        jp = jm

    n = jy - jp
    leap_j = leap_j + _div(n, 33) * 8 + _div(((n % 33) + 3), 4)
    if (jump % 33) == 4 and (jump - n) == 4:
        leap_j += 1

    leap_g = _div(gy, 4) - _div((_div(gy, 100) + 1) * 3, 4) - 150
    march = 20 + leap_j - leap_g

    if (jump - n) < 6:
        n = n - jump + _div(jump + 4, 33) * 33
    leap = (((n + 1) % 33) - 1) % 4
    if leap == -1:
        leap = 4
    return leap, gy, march


def is_jalali_leap_year(jy: int) -> bool:
    """Return True iff Jalali year `jy` is a 366-day leap year (e.g. 1403 -> True, 1404 -> False)."""
    leap, _, _ = _jalali_cal(jy)
    return leap == 0


def jalali_days_in_month(jy: int, jm: int) -> int:
    if jm < 1 or jm > 12:
        raise ValueError(f"Invalid Jalali month: {jm}")
    if jm <= 6:
        return 31
    if jm <= 11:
        return 30
    return 30 if is_jalali_leap_year(jy) else 29


def _g2d(gy: int, gm: int, gd: int) -> int:
    d = (
        _div((gy + _div(gm - 8, 6) + 100100) * 1461, 4)
        + _div(153 * ((gm + 9) % 12) + 2, 5)
        + gd
        - 34840408
    )
    d = d - _div(_div(gy + 100100 + _div(gm - 8, 6), 100) * 3, 4) + 752
    return d


def _d2g(jdn: int) -> tuple[int, int, int]:
    j = 4 * jdn + 139361631
    j = j + _div(_div(4 * jdn + 183187720, 146097) * 3, 4) * 4 - 3908
    i = _div((j % 1461), 4) * 5 + 308
    gd = _div((i % 153), 5) + 1
    gm = (_div(i, 153) % 12) + 1
    gy = _div(j, 1461) - 100100 + _div(8 - gm, 6)
    return gy, gm, gd


def _j2d(jy: int, jm: int, jd: int) -> int:
    _, gy, march = _jalali_cal(jy)
    return _g2d(gy, 3, march) + (jm - 1) * 31 - _div(jm, 7) * (jm - 7) + jd - 1


def _d2j(jdn: int) -> tuple[int, int, int]:
    gy, _, _ = _d2g(jdn)
    jy = gy - 621
    leap, _, march = _jalali_cal(jy)
    jdn1f = _g2d(gy, 3, march)
    k = jdn - jdn1f
    if k >= 0:
        if k <= 185:
            jm = 1 + _div(k, 31)
            jd = (k % 31) + 1
            return jy, jm, jd
        k -= 186
    else:
        jy -= 1
        k += 179
        if leap == 1:
            k += 1
    jm = 7 + _div(k, 30)
    jd = (k % 30) + 1
    return jy, jm, jd


def jalali_to_gregorian(jy: int, jm: int, jd: int) -> _dt.date:
    """Convert a validated Jalali `(jy, jm, jd)` date into a `datetime.date`."""
    max_day = jalali_days_in_month(jy, jm)
    if jd < 1 or jd > max_day:
        raise ValueError(f"Invalid Jalali date: {jy:04d}-{jm:02d}-{jd:02d} (max day {max_day})")
    gy, gm, gd = _d2g(_j2d(jy, jm, jd))
    return _dt.date(gy, gm, gd)


def gregorian_to_jalali(gy: int, gm: int, gd: int) -> tuple[int, int, int]:
    """Convert a validated Gregorian `(gy, gm, gd)` date into `(jy, jm, jd)`."""
    _dt.date(gy, gm, gd)  # Validates Gregorian calendar bounds & leap years
    return _d2j(_g2d(gy, gm, gd))


_ISO_FULL_RE = re.compile(r"(?<!\d)(20\d{2}|19\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])(?!\d)")
_JALALI_FULL_RE = re.compile(r"(?<!\d)(1[34]\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])(?!\d)")
_PERSIAN_MONTH_PAT = "|".join(sorted(JALALI_MONTH_NAMES.keys(), key=len, reverse=True))
_JALALI_NAMED_RE = re.compile(
    rf"(?<!\d)(0?[1-9]|[12]\d|3[01])\s+({_PERSIAN_MONTH_PAT})\s+(1[34]\d{{2}})(?!\d)",
    re.IGNORECASE,
)
_JALALI_YEAR_CONTEXT_RE = re.compile(
    r"(?:سال|مصوبه|آیین‌نامه|آیین نامه|بودجه|گزارش|نسخه|قانون|guide|policy|report|doc|_|-)[\s_:-]*(1[34]\d{2})(?!\d)",
    re.IGNORECASE,
)
_GREGORIAN_YEAR_RE = re.compile(r"(?<!\d)(20[0-3]\d|19[89]\d)(?!\d)")


def extract_canonical_dates(text: str) -> list[_dt.date]:
    """Extract Gregorian & Persian/Jalali dates from text, normalized to `datetime.date`."""
    if not text:
        return []
    norm = text.translate(_PERSIAN_DIGIT_TRANS)
    found: list[_dt.date] = []

    for m in _ISO_FULL_RE.finditer(norm):
        try:
            found.append(_dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass

    for m in _JALALI_FULL_RE.finditer(norm):
        try:
            found.append(jalali_to_gregorian(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass

    for m in _JALALI_NAMED_RE.finditer(norm):
        month_num = JALALI_MONTH_NAMES.get(m.group(2).lower())
        if month_num:
            try:
                found.append(jalali_to_gregorian(int(m.group(3)), month_num, int(m.group(1))))
            except ValueError:
                pass

    # If no full date found, capture contextual Jalali/Gregorian years (mapped to mid-year for comparison)
    if not found:
        for m in _JALALI_YEAR_CONTEXT_RE.finditer(norm):
            try:
                found.append(jalali_to_gregorian(int(m.group(1)), 6, 15))
            except ValueError:
                pass
        for m in _GREGORIAN_YEAR_RE.finditer(norm):
            yr = int(m.group(1))
            found.append(_dt.date(yr, 6, 15))

    return sorted(set(found))
