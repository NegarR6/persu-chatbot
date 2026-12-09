# policies.py
from __future__ import annotations

import re

# Persian/Arabic character + digit normalization aligned with persu-backend/search.py
_CHAR_MAP = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "أ": "ا",
        "إ": "ا",
        "آ": "آ",
        "ة": "ه",
        "ۀ": "ه",
        "0": "۰",
        "1": "۱",
        "2": "۲",
        "3": "۳",
        "4": "۴",
        "5": "۵",
        "6": "۶",
        "7": "۷",
        "8": "۸",
        "9": "۹",
        "٠": "۰",
        "١": "۱",
        "٢": "۲",
        "٣": "۳",
        "٤": "۴",
        "٥": "۵",
        "٦": "۶",
        "٧": "۷",
        "٨": "۸",
        "٩": "۹",
    }
)

FA_TO_EN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def normalize_text(text: str) -> str:
    """Normalize Persian/Arabic variants, digits, ZWNJ, and colloquial verbs."""
    if not text:
        return ""
    cleaned = text.translate(_CHAR_MAP)
    cleaned = cleaned.replace("\u200c", " ").replace("\u200d", " ")
    cleaned = re.sub(r"\bنمی\s+", "نمی", cleaned)
    cleaned = re.sub(r"\bمی\s+", "می", cleaned)
    return " ".join(cleaned.split())


def to_english_digits(text: str) -> str:
    return (text or "").translate(FA_TO_EN_DIGITS)


SYSTEM_TRUTHFULNESS_POLICY = (
    "هرگز اطلاعاتی از قبیل قیمت، امتیاز، ساعت کاری، شماره تماس، امکانات یا وضعیت ظرفیت/فعال بودن مجموعه را "
    "جعل یا حدس نزنید. اگر مقداری در داده‌های دریافتی از سامانه ثبت نشده یا نامشخص (None) است، "
    "آن را «نامشخص» اعلام کنید و هرگز عدد صفر یا عبارت رایگان/فعال را جایگزین آن نکنید."
)


def format_facility_context_for_llm(facility: dict[str, object]) -> dict[str, object]:
    """Return a clean facility dict omitting None/unknown fields for LLM context."""
    return {k: v for k, v in facility.items() if v is not None}


def extract_weekdays(text: str) -> list[str]:
    """Extract Persian weekdays without 'شنبه' colliding with compound days."""
    if not text:
        return []
    t = text.replace("\u200c", " ")
    t = re.sub(r"یک\s+شنبه", "یکشنبه", t)
    t = re.sub(r"دو\s+شنبه", "دوشنبه", t)
    t = re.sub(r"سه\s*شنبه", "سه شنبه", t)
    t = re.sub(r"چهار\s+شنبه", "چهارشنبه", t)
    t = re.sub(r"پنج\s+شنبه", "پنجشنبه", t)

    compound_days = ["یکشنبه", "دوشنبه", "سه شنبه", "چهارشنبه", "پنجشنبه", "جمعه"]
    found: list[str] = []
    temp = t
    for day in compound_days:
        if day in temp:
            found.append(day)
            temp = temp.replace(day, " ")

    if "شنبه" in temp:
        found.insert(0, "شنبه")

    return found


# Canonical sports supported by persu-backend (aligned with apps/resources/search.py)
# Maps user keyword -> canonical query term understood by backend search
SPORT_SYNONYMS: dict[str, str] = {
    "فوتسال": "فوتسال",
    "فوتبال": "فوتبال",
    "چمن مصنوعی": "چمن مصنوعی",
    "چمن": "چمن مصنوعی",
    "استخر": "استخر",
    "شنا": "استخر",
    "پدل": "پدل",
    "تنیس روی میز": "تنیس روی میز",
    "پینگ پنگ": "تنیس روی میز",
    "تنیس": "تنیس",
    "بدمینتون": "بدمینتون",
    "والیبال": "والیبال",
    "بسکتبال": "بسکتبال",
    "هندبال": "هندبال",
    "بدنسازی": "بدنسازی",
    "باشگاه بدنسازی": "بدنسازی",
    "فیتنس": "بدنسازی",
    "یوگا": "یوگا",
    "پیلاتس": "یوگا",
    "رزمی": "رزمی",
    "کاراته": "رزمی",
    "تکواندو": "رزمی",
    "جودو": "رزمی",
    "بوکس": "رزمی",
    "کشتی": "کشتی",
    "سنگ نوردی": "سنگ نوردی",
    "صخره نوردی": "سنگ نوردی",
    "بولدرینگ": "سنگ نوردی",
    "ژیمناستیک": "ژیمناستیک",
    "اسکواش": "اسکواش",
    "بیلیارد": "بیلیارد",
    "اسنوکر": "بیلیارد",
    "بولینگ": "بولینگ",
    "چندمنظوره": "سالن ورزشی",
}

# Default recommended player counts for split-cost (دونگ) calculations when user omits count
DEFAULT_PLAYERS_BY_SPORT: dict[str, int] = {
    "فوتسال": 10,
    "فوتبال": 14,
    "چمن مصنوعی": 12,
    "والیبال": 12,
    "بسکتبال": 10,
    "هندبال": 14,
    "پدل": 4,
    "تنیس": 2,
    "بدمینتون": 2,
    "تنیس روی میز": 2,
    "اسکواش": 2,
}

# Major Iranian cities for fast SQL-indexed filtering via `city` query parameter
IRAN_CITIES: tuple[str, ...] = (
    "تهران", "مشهد", "اصفهان", "شیراز", "تبریز", "کرج", "قم", "اهواز",
    "کرمانشاه", "ارومیه", "رشت", "زاهدان", "همدان", "کرمان", "یزد",
    "اردبیل", "بندرعباس", "اراک", "اسلامشهر", "زنجان", "سنندج", "قزوین",
    "خرم آباد", "گرگان", "ساری", "کاشان", "بابل", "کیش", "بوشهر", "بیرجند",
    "ایلام", "بجنورد", "سمنان", "شهرکرد", "یاسوج", "قشم", "لاهیجان", "انزلی",
)

# Persu platform policy documents (RAG knowledge base — no hardcoded mock venue names)
POLICY_DOCUMENTS: list[dict[str, object]] = [
    {
        "topic": "قوانین کنسلی، لغو رزرو و بازپرداخت وجه",
        "keywords": ["کنسلی", "کنسلیتون", "لغو", "بازپرداخت", "جریمه", "استرداد", "پس گرفتن", "چند ساعت قبل"],
        "content": (
            "۱. لغو رزرو تا ۲۴ ساعت پیش از شروع سانس معمولاً بدون جریمه و با بازگشت کامل مبلغ انجام می‌شود.\n"
            "۲. در بازه ۱۲ تا ۲۴ ساعت مانده به سانس، امکان اعمال درصد جریمه کنسلی مطابق مقررات هر مجموعه وجود دارد.\n"
            "۳. در کمتر از ۱۲ ساعت مانده به سانس، به دلیل تکمیل ظرفیت، معمولاً امکان استرداد وجه وجود ندارد؛ برای شرایط دقیق هر مجموعه صفحه جزئیات آن را بررسی کنید."
        ),
    },
    {
        "topic": "شرایط آب و هوایی و بارندگی در زمین‌های روباز",
        "keywords": ["باران", "بارون", "برف", "آب و هوا", "طوفان", "خیس", "بارندگی"],
        "content": (
            "در زمین‌های روباز (مانند زمین‌های چمن، تنیس یا پدل روباز)، در صورت نامساعد بودن شرایط جوی و عدم امکان برگزاری بازی با تایید مدیریت مجموعه، "
            "امکان جابه‌جایی سانس یا بازگشت وجه بدون جریمه فراهم می‌شود."
        ),
    },
    {
        "topic": "تجهیزات ورزشی، توپ، راکت و لباس مناسب",
        "keywords": ["راکت", "توپ", "کفش", "لباس", "وسایل", "تجهیزات", "اجاره راکت", "مایو"],
        "content": (
            "همراه داشتن کفش ورزشی استاندارد متناسب با کفپوش سالن (و تجهیزات شخصی در رشته‌هایی مثل شنا یا بدنسازی) الزامی است. "
            "امکان تحویل امانی توپ یا اجاره راکت بسته به امکانات ثبت‌شده هر مجموعه متفاوت است و می‌توانید از جزئیات مجموعه استعلام بگیرید."
        ),
    },
    {
        "topic": "قوانین حضور، تاخیر و ظرفیت مجاز",
        "keywords": ["تاخیر", "دیر برسن", "دیر برسیم", "دیر بشه", "دیر بیایم", "چند نفر", "ظرفیت مجاز", "مقررات حضور"],
        "content": (
            "توصیه می‌شود حداقل ۱۵ دقیقه پیش از شروع سانس در مجموعه حضور داشته باشید؛ تاخیر بازیکنان موجب تمدید زمان سانس نخواهد شد. "
            "رعایت سقف مجاز تعداد نفرات و قوانین تفکیک سانس‌های بانوان و آقایان در هر مجموعه الزامی است."
        ),
    },
    {
        "topic": "ساعت کاری، امکانات رفاهی و نحوه ارتباط با مجموعه‌ها",
        "keywords": ["ساعت کاری", "تا چه ساعتی بازه", "کی بازه", "تلفن", "شماره تماس", "کافه", "بوفه", "پارکینگ"],
        "content": (
            "ساعت کاری، شماره تماس، آدرس دقیق و لیست امکانات رفاهی (مانند پارکینگ، دوش، بوفه و رختکن) برای هر مجموعه به صورت مجزا در پروفایل آن در سامانه پرسو ثبت شده است؛ "
            "نام مجموعه مورد نظرتان را بپرسید تا اطلاعات دقیقش را برای شما بررسی کنم."
        ),
    },
    {
        "topic": "رزرو گروهی، قرارداد سازمانی و حساب کاربری",
        "keywords": ["تخفیف", "شرکتی", "قرارداد", "بلندمدت", "دانشجویی", "تورنمنت", "ماهیانه", "ثبت نام", "حساب کاربری"],
        "content": (
            "در سامانه پرسو می‌توانید با شماره موبایل خود ثبت‌نام و وارد حساب کاربری شوید، مجموعه‌های ورزشی سراسر کشور را جستجو و مقایسه کنید "
            "و برای هماهنگی قراردادهای بلندمدت یا تخفیف‌های گروهی از طریق اطلاعات تماس همان مجموعه اقدام نمایید."
        ),
    },
]


def search_policies(user_query: str, force_all: bool = False) -> str:
    """Retrieve relevant Persu platform policies for RAG injection."""
    norm_q = normalize_text(user_query)
    matched_docs: list[str] = []

    for doc in POLICY_DOCUMENTS:
        keywords = doc["keywords"]
        if any(normalize_text(kw) in norm_q for kw in keywords):
            matched_docs.append(f"• {doc['topic']}:\n{doc['content']}")

    if not matched_docs and force_all:
        matched_docs = [f"• {doc['topic']}:\n{doc['content']}" for doc in POLICY_DOCUMENTS[:4]]

    return "\n\n".join(matched_docs)