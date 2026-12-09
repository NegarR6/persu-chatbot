# advanced_intents.py
from __future__ import annotations

import hashlib
import re
from typing import Any, Literal, Optional

from persu_client import persu_client
from policies import SPORT_SYNONYMS, normalize_text
from session_store import SessionData

# Sports genuinely NOT supported by persu-backend's search catalogue (search.py).
# Deliberately excludes swimming, gym, yoga, badminton, table tennis, martial arts,
# climbing, squash, billiard, bowling, handball, gymnastics, and wrestling.
UNSUPPORTED_SPORTS_MAP: dict[str, str] = {
    "اسب سواری": "اسب‌سواری و سوارکاری",
    "سوارکاری": "اسب‌سواری و سوارکاری",
    "چوگان": "چوگان و سوارکاری",
    "اسکی": "اسکی",
    "پینت بال": "پینت‌بال",
    "کارتینگ": "کارتینگ",
    "تیراندازی": "تیراندازی",
    "گلف": "گلف",
    "هاکی": "هاکی",
    "شمشیربازی": "شمشیربازی",
    "اسکیت": "اسکیت",
    "دوچرخه سواری": "دوچرخه‌سواری",
    "شطرنج": "شطرنج",
    "دارت": "دارت",
    "فوتبال دستی": "فوتبال‌دستی",
    "پاراگلایدر": "پاراگلایدر",
    "ماساژ": "ماساژ و اسپا",
    "اسپا": "ماساژ و اسپا",
    "واترپلو": "واترپلو",
}

CAPACITY_CONDITION_TRIGGERS = (
    "خالی نداره", "جا نداره", "پره", "پر شده", "پر بود", "نداشت",
    "غیرفعاله", "غیرفعال هست", "غیرفعال بود", "غیرفعال است", "فعال نیست",
    "بسته است", "بستس", "بسته بود",
    "خالی داره", "جا داره", "فعاله", "فعال هست", "فعال بود", "فعال است",
    "موجوده", "موجود هست", "باز هست", "بازه",
)

NEGATIVE_CONDITION_MARKERS = (
    "خالی نداره", "جا نداره", "پره", "پر شده", "پر بود", "نداشت",
    "غیرفعاله", "غیرفعال هست", "غیرفعال بود", "غیرفعال است", "فعال نیست",
    "بسته است", "بستس", "بسته بود",
)

META_COMPLAINT_PATTERNS = (
    "چرا نپرسیدی", "چرا خودت", "چرا نگفتی", "چرا اولش نگفتی",
    "منظورم چه سالن", "اشتباه شد", "اشتباه رزرو", "کی گفت",
    "منظورم یه سالن دیگه", "سرخود", "شیطونی", "حواست نیست",
)

BOT_OPINION_TRIGGERS = (
    "دوست داری", "علاقه داری", "بلدی", "بازی میکنی", "خوشت میاد", "عاشق",
)

WARM_GREETING_TRIGGERS = (
    "چطوری", "خوبی", "حالت چطوره", "چه خبر", "عزیز", "عشقم", "فدات", "قربونت",
)

COMPARE_PRONOUN_STOPWORDS = {
    "اینا", "اینارو", "اینها", "اینهارو", "این دو تا", "این دوتا", "این دو مورد",
    "هم", "همدیگر", "یکدیگر", "اونا", "اونارو", "کدوم", "کدومشون", "بهتره", "چیه",
}


def detect_unsupported_sport(text: str) -> str:
    """Detect sports that are genuinely outside Persu's venue catalogue."""
    norm_t = normalize_text(text)
    tokens = set(norm_t.split())

    for kw, title in UNSUPPORTED_SPORTS_MAP.items():
        norm_kw = normalize_text(kw)
        if len(norm_kw) <= 4 and " " not in norm_kw:
            if norm_kw in tokens:
                return title
        elif norm_kw in norm_t:
            return title
    return ""


def detect_meta_complaint(text: str) -> bool:
    norm_t = normalize_text(text)
    return any(normalize_text(p) in norm_t for p in META_COMPLAINT_PATTERNS)


def detect_warm_greeting(text: str) -> bool:
    norm_t = normalize_text(text)
    return any(normalize_text(w) in norm_t for w in WARM_GREETING_TRIGGERS)


def detect_bot_opinion(text: str) -> tuple[bool, Optional[str]]:
    """
    Detect personal questions addressed to the bot (e.g. 'خودت پدل بازی میکنی؟').
    Returns (has_opinion_question, mentioned_sport_or_none).
    """
    norm_t = normalize_text(text)
    if not any(normalize_text(tr) in norm_t for tr in BOT_OPINION_TRIGGERS):
        return False, None

    # Focus on the personal clause if embedded inside a multi-intent message
    clause = norm_t.split("خودت")[-1] if "خودت" in norm_t else norm_t

    unsp = detect_unsupported_sport(clause)
    if unsp:
        return True, unsp

    for kw in sorted(SPORT_SYNONYMS.keys(), key=len, reverse=True):
        if normalize_text(kw) in clause:
            return True, SPORT_SYNONYMS[kw]

    return True, None


def has_split_cost_question(text: str) -> bool:
    """
    Distinguish asking for split-cost calculation ('دونگش چقدر میشه؟')
    from stating a per-person budget constraint ('نفری ۳۶ تومن داریم').
    """
    norm_t = normalize_text(text)
    explicit_questions = (
        "نفری چقدر", "نفری چند", "دونگش", "دنگش",
        "سهم هر نفر چقدر", "سهم هر نفر چند", "تقسیم کنیم نفری",
    )
    if any(q in norm_t for q in explicit_questions):
        return True

    if ("دونگ" in norm_t or "دنگ" in norm_t) and any(
        w in norm_t for w in ("چقدر", "چند", "حساب", "محاسبه", "بگو", "میشه", "میشود", "؟", "?")
    ):
        return True

    return False


def detect_cancel_or_status_intent(text: str) -> Literal["", "cancel", "status"]:
    """
    Identify reservation cancellation or booking status queries while
    never intercepting policy/FAQ questions ('قوانین کنسلی چطوره؟').
    """
    norm_t = normalize_text(text)
    if any(w in norm_t for w in ("قوانین", "قانون", "شرایط", "جریمه", "مقررات")):
        return ""

    status_patterns = (
        "چی رزرو کردم", "چی رزرو شد", "رزروهای من", "رزروهام", "وضعیت رزرو",
        "لیست رزرو", "فاکتورهای من", "فاکتورم", "پیگیری رزرو",
    )
    if any(p in norm_t for p in status_patterns):
        return "status"

    cancel_patterns = (
        "لغو رزرو", "کنسل کن", "کنسلش کن", "لغوش کن", "رزروم رو کنسل",
        "رزرو رو کنسل", "میخوام کنسل", "پشیمون شدم", "منصرف شدم", "ابطال رزرو",
    )
    if any(p in norm_t for p in cancel_patterns):
        return "cancel"

    return ""


def extract_comparison_targets(text: str) -> list[str]:
    """
    Extract two explicit facility names/queries from direct comparison requests:
      - 'استخر المپیک تهران رو با استخر عمومی مهر مقایسه کن'
      - 'مقایسه استخر المپیک تهران و استخر عمومی مهر'
      - 'فرق بین زمین فوتبال پارس و چمن مصنوعی انقلاب چیه؟'
    Returns [] when the user compares previous context items ('اینارو با هم مقایسه کن').
    """
    norm_t = normalize_text(text)
    # Remove trailing question/action phrases first
    cleaned = re.sub(
        r"(مقایسه\s*کن|مقایسشون\s*کن|مقایسه\s*بین|مقایسه|فرق\s*بین|فرق|تفاوت\s*بین|تفاوت|"
        r"کدوم\s*بهتره|کدام\s*بهتر\s*است|چیه|چیست|برام|لطفا|لطفاً|؟|\?)",
        " ",
        norm_t,
    )
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return []

    # Strip side clauses like "راستی دونگش چقدر میشه"
    cleaned = re.split(r"راستی|در ضمن|ضمنا", cleaned)[0].strip()

    # Prefer splitting by "رو با" / "را با" / "با" (excluding "با هم")
    parts: list[str] = []
    if re.search(r"\s+(?:رو\s+|را\s+)?با\s+", cleaned) and "با هم" not in cleaned:
        parts = re.split(r"\s+(?:رو\s+|را\s+)?با\s+", cleaned, maxsplit=1)
    elif " و " in cleaned:
        parts = re.split(r"\s+و\s+", cleaned, maxsplit=1)

    if len(parts) != 2:
        return []

    valid_targets: list[str] = []
    for p in parts:
        item = re.sub(r"^(?:بین|مجموعه|بین\s+مجموعه)\s+", "", p.strip())
        item = re.sub(r"\s+(?:رو|را)$", "", item).strip()
        if len(item) >= 3 and item not in COMPARE_PRONOUN_STOPWORDS:
            valid_targets.append(item)

    return valid_targets if len(valid_targets) == 2 else []


def parse_conditional_query(text: str) -> Optional[dict[str, Any]]:
    """
    Parse conditional availability logic:
      'اگه استخر پارس پره، وگرنه استخر المپیک تهران رو بیار'
      'اگر استخر المپیک فعاله همونو رزرو کن وگرنه استخر مهر رو نشون بده'
    """
    norm_t = normalize_text(text)
    if not ("اگه" in norm_t or "اگر" in norm_t):
        return None
    if not any(normalize_text(tr) in norm_t for tr in CAPACITY_CONDITION_TRIGGERS):
        return None

    parts = re.split(
        r"وگرنه|در غیر این\s*صورت|اما اگه|اما اگر|ولی اگه|ولی اگر|[،,]",
        text,
        maxsplit=1,
    )
    primary_raw = parts[0].strip()
    secondary_raw = parts[1].strip() if len(parts) > 1 else ""
    secondary_clean = re.sub(
        r"^(?:وگرنه|در غیر این\s*صورت|اما|ولی|پس)\s*",
        "",
        secondary_raw,
    ).strip()

    norm_prim = normalize_text(primary_raw)
    is_negative = any(normalize_text(m) in norm_prim for m in NEGATIVE_CONDITION_MARKERS)
    wants_book_primary = any(
        w in norm_prim for w in ("رزرو کن", "رزروش کن", "همونو بگیر", "بگیر", "قفل کن", "ثبت کن")
    )

    # Extract clean facility reference from primary clause without destroying words inside venue names
    target = re.sub(r"^(?:اگه|اگر)\s+", "", norm_prim)
    for phrase in sorted(CAPACITY_CONDITION_TRIGGERS, key=len, reverse=True):
        target = target.replace(normalize_text(phrase), " ")
    target = re.sub(
        r"(?:همونو\s*رزرو\s*کن|رزرو\s*کن|رزروش\s*کن|قفل\s*کن|ثبت\s*کن|برام\s*بگیر|بگیر|همونو|همین|در\s*سامانه)",
        " ",
        target,
    )
    target = " ".join(target.split()).strip()

    return {
        "primary_raw": primary_raw,
        "primary_target": target,
        "fallback_clause": secondary_clean,
        "is_negative_condition": is_negative,
        "wants_book_primary": wants_book_primary,
    }


async def resolve_user_nickname(
    authorization_header: Optional[str],
    session: SessionData,
) -> str:
    """
    Fetch authenticated user's display name from GET /api/me once per token
    and cache ONLY a short SHA-256 fingerprint + display name (never the raw JWT).
    """
    if not authorization_header or not authorization_header.startswith("Bearer "):
        return ""

    token_fp = hashlib.sha256(authorization_header.encode("utf-8")).hexdigest()[:12]
    if session.last_filters.get("_auth_fp") == token_fp:
        return str(session.last_filters.get("_auth_name", ""))

    user = await persu_client.get_user_profile(authorization_header)
    nickname = str((user or {}).get("nickName") or "").strip()
    session.last_filters["_auth_fp"] = token_fp
    session.last_filters["_auth_name"] = nickname
    return nickname