# jalali_utils.py
from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone as dt_timezone
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from policies import normalize_text, to_english_digits

MIN_YEAR = 1
MAX_YEAR = 3177

_BREAKS = (
    -61, 9, 38, 199, 426, 686, 756, 818, 1111, 1181,
    1210, 1635, 2060, 2097, 2192, 2262, 2324, 2394, 2456, 3178,
)

_JALALI_DATE_RE = re.compile(r"\b(1[34]\d{2})[-/](\d{1,2})[-/](\d{1,2})\b")

# Python weekday(): Monday=0 ... Saturday=5, Sunday=6
_PERSIAN_WEEKDAY_TO_PYTHON = [
    ("پنج شنبه", 3),
    ("پنجشنبه", 3),
    ("چهارشنبه", 2),
    ("چهار شنبه", 2),
    ("سه شنبه", 1),
    ("دوشنبه", 0),
    ("یکشنبه", 6),
    ("یک شنبه", 6),
    ("شنبه", 5),
    ("جمعه", 4),
]

_WORD_NUMBERS = {
    "یک": 1, "یه": 1, "دو": 2, "سه": 3, "چهار": 4, "پنج": 5, "شش": 6,
}


def tehran_tz():
    """Return Asia/Tehran tzinfo with safe +03:30 fallback on Windows without tzdata."""
    try:
        return ZoneInfo("Asia/Tehran")
    except (ZoneInfoNotFoundError, ValueError):
        return dt_timezone(timedelta(hours=3, minutes=30))


def now_tehran() -> datetime:
    return datetime.now(tz=tehran_tz())


def _div(a: int, b: int) -> int:
    return a // b if a >= 0 else -((-a) // b)


def _jal_cal(year: int) -> tuple[int, int, int]:
    if not MIN_YEAR <= year <= MAX_YEAR:
        raise ValueError("Jalali year is out of range.")
    gregorian_year = year + 621
    leap_jalali = -14
    previous_break = _BREAKS[0]
    jump = 0
    for current_break in _BREAKS[1:]:
        jump = current_break - previous_break
        if year < current_break:
            break
        leap_jalali += (jump // 33) * 8 + (jump % 33) // 4
        previous_break = current_break

    years_from_break = year - previous_break
    leap_jalali += (years_from_break // 33) * 8
    leap_jalali += (years_from_break % 33 + 3) // 4
    if jump % 33 == 4 and jump - years_from_break == 4:
        leap_jalali += 1

    leap_gregorian = gregorian_year // 4 - ((gregorian_year // 100 + 1) * 3) // 4 - 150
    march = 20 + leap_jalali - leap_gregorian

    if jump - years_from_break < 6:
        years_from_break = years_from_break - jump + (jump + 4) // 33 * 33
    leap = (years_from_break + 1) % 33 - 1
    leap = 4 if leap == -1 else leap % 4
    return leap, gregorian_year, march


def is_leap_year(year: int) -> bool:
    return _jal_cal(year)[0] == 0


def days_in_month(year: int, month: int) -> int:
    if month <= 6:
        return 31
    if month <= 11:
        return 30
    return 30 if is_leap_year(year) else 29


def _gregorian_to_jdn(year: int, month: int, day: int) -> int:
    value = (
        _div((year + _div(month - 8, 6) + 100100) * 1461, 4)
        + (153 * ((month + 9) % 12) + 2) // 5
        + day
        - 34840408
    )
    return value - _div(_div(year + 100100 + _div(month - 8, 6), 100) * 3, 4) + 752


def _jdn_to_gregorian(jdn: int) -> tuple[int, int, int]:
    value = 4 * jdn + 139361631
    value += (((4 * jdn + 183187720) // 146097) * 3 // 4) * 4 - 3908
    intermediate = ((value % 1461) // 4) * 5 + 308
    day = (intermediate % 153) // 5 + 1
    month = ((intermediate // 153) % 12) + 1
    year = value // 1461 - 100100 + _div(8 - month, 6)
    return year, month, day


def _jalali_to_jdn(year: int, month: int, day: int) -> int:
    _, gregorian_year, march = _jal_cal(year)
    return (
        _gregorian_to_jdn(gregorian_year, 3, march)
        + (month - 1) * 31
        - (month // 7) * (month - 7)
        + day
        - 1
    )


def _jdn_to_jalali(jdn: int) -> tuple[int, int, int]:
    gregorian_year, _, _ = _jdn_to_gregorian(jdn)
    year = gregorian_year - 621
    leap, _, march = _jal_cal(year)
    first_day_jdn = _gregorian_to_jdn(gregorian_year, 3, march)
    offset = jdn - first_day_jdn
    if offset >= 0:
        if offset <= 185:
            return year, 1 + offset // 31, offset % 31 + 1
        offset -= 186
    else:
        year -= 1
        offset += 179 + (1 if leap == 1 else 0)
    return year, 7 + offset // 30, offset % 30 + 1


def jalali_to_gregorian(year: int, month: int, day: int) -> date:
    if not MIN_YEAR <= year <= MAX_YEAR or not 1 <= month <= 12 or not 1 <= day <= days_in_month(year, month):
        raise ValueError("Invalid Jalali date.")
    gy, gm, gd = _jdn_to_gregorian(_jalali_to_jdn(year, month, day))
    return date(gy, gm, gd)


def gregorian_to_jalali(value: date) -> tuple[int, int, int]:
    return _jdn_to_jalali(_gregorian_to_jdn(value.year, value.month, value.day))


def format_jalali_date(value: date) -> str:
    y, m, d = gregorian_to_jalali(value)
    return f"{y:04d}-{m:02d}-{d:02d}"


def extract_jalali_date(text: str, now: Optional[datetime] = None) -> Optional[str]:
    """Extract an explicit or relative Persian date from text as Jalali YYYY-MM-DD."""
    en_t = to_english_digits(normalize_text(text))
    m = _JALALI_DATE_RE.search(en_t)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            jalali_to_gregorian(y, mo, d)
            return f"{y:04d}-{mo:02d}-{d:02d}"
        except ValueError:
            return None

    ref_date = (now or now_tehran()).astimezone(tehran_tz()).date()
    if "پس فردا" in en_t:
        return format_jalali_date(ref_date + timedelta(days=2))
    if "فردا" in en_t:
        return format_jalali_date(ref_date + timedelta(days=1))
    if "امروز" in en_t:
        return format_jalali_date(ref_date)

    # Check weekday names (longest first so چهارشنبه doesn't collide with شنبه)
    for label, target_wd in _PERSIAN_WEEKDAY_TO_PYTHON:
        if normalize_text(label) in en_t:
            delta = (target_wd - ref_date.weekday()) % 7
            if delta == 0:
                delta = 7
            return format_jalali_date(ref_date + timedelta(days=delta))

    return None


def extract_start_time_hhmm(text: str) -> Optional[str]:
    """Extract local start time as HH:MM (24h) from Persian/English user text."""
    en_t = to_english_digits(normalize_text(text))

    # 1. Explicit HH:MM format (e.g. 18:00 or 09:30)
    m_colon = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", en_t)
    if m_colon:
        h, mi = int(m_colon.group(1)), int(m_colon.group(2))
        return f"{h:02d}:{mi:02d}"

    # 2. "ساعت 20" or "ساعت 8 شب" or "ساعت 9 صبح"
    m_hour = re.search(r"ساعت\s*(\d{1,2})(?:\s*(صبح|ظهر|عصر|شب|بعدازظهر))?", en_t)
    if m_hour:
        h = int(m_hour.group(1))
        period = m_hour.group(2) or ""
        if period in {"عصر", "شب", "بعدازظهر"} and 1 <= h <= 11:
            h += 12
        if 0 <= h <= 23:
            return f"{h:02d}:00"

    return None


def extract_sessions_count(text: str, max_sessions: int = 12) -> int:
    """Extract consecutive one-hour session count (default 1, capped at max_sessions)."""
    en_t = to_english_digits(normalize_text(text))
    # Strip dates (1405-09-25) and clock times (ساعت 18, 18:00) so day numbers never collide with 'ساعت'
    cleaned = re.sub(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", " ", en_t)
    cleaned = re.sub(r"ساعت\s*\d{1,2}(?::\d{2})?(?:\s*(?:صبح|ظهر|عصر|شب|بعدازظهر))?", " ", cleaned)
    cleaned = re.sub(r"\b\d{1,2}:\d{2}\b", " ", cleaned)

    m_num = re.search(r"\b(\d+)\s*سانس\b", cleaned) or re.search(r"\b(\d+)\s*ساعت\b", cleaned)
    if m_num:
        val = int(m_num.group(1))
        return max(1, min(val, max_sessions))

    for word, val in _WORD_NUMBERS.items():
        if re.search(rf"\b{word}\s*(?:سانس|ساعت)", cleaned):
            return max(1, min(val, max_sessions))
    return 1