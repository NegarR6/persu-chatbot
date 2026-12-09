# tests/test_advanced_intents.py
import pytest
from unittest.mock import AsyncMock

import bot
from policies import normalize_text
from session_store import SessionData

MOCK_CATALOG = [
    {
        "id": "aaaa1111-1111-1111-1111-111111111111",
        "name": "استخر المپیک تهران",
        "description": "استخر سرپوشیده ۵۰ متری در ونک",
        "category": "Swimming",
        "type": "استخر المپیک",
        "location": "تهران، ونک",
        "city": "تهران",
        "price": 350000.0,
        "rating": 4.7,
        "availability": True,
        "gender": "بانوان و آقایان",
        "opening_hours": "۰۸:۰۰ تا ۲۳:۰۰",
        "amenities": ["سونا", "جکوزی"],
    },
    {
        "id": "bbbb2222-2222-2222-2222-222222222222",
        "name": "استخر عمومی مهر",
        "description": "استخر سرپوشیده در نارمک",
        "category": "Swimming",
        "type": "استخر عمومی",
        "location": "تهران، نارمک",
        "city": "تهران",
        "price": 300000.0,
        "rating": 4.2,
        "availability": True,
        "gender": "آقایان",
        "amenities": ["دوش"],
    },
    {
        "id": "cccc3333-3333-3333-3333-333333333333",
        "name": "استخر سرپوشیده پارس",
        "description": "استخر آب گرم در پاسداران",
        "category": "Swimming",
        "type": "استخر سرپوشیده",
        "location": "تهران، پاسداران",
        "city": "تهران",
        "price": 380000.0,
        "rating": 4.4,
        "availability": False,
        "gender": "بانوان",
        "amenities": ["سونا"],
    },
]


@pytest.fixture
def realistic_mock_backend(monkeypatch):
    async def fake_search(q="", city="", facility_type="", limit=None):
        norm_q = normalize_text(q)
        tokens = [t for t in norm_q.split() if len(t) >= 2]
        matched = []
        for item in MOCK_CATALOG:
            blob = normalize_text(f"{item['name']} {item['type']} {item['location']} {item['description']}")
            if not tokens or all(t in blob for t in tokens):
                matched.append(dict(item))
        if not matched and tokens:
            for item in MOCK_CATALOG:
                blob = normalize_text(f"{item['name']} {item['type']} {item['location']}")
                if any(t in blob for t in tokens):
                    matched.append(dict(item))
        return matched[:limit] if limit else matched

    async def fake_detail(fid):
        for item in MOCK_CATALOG:
            if item["id"] == fid:
                return dict(item)
        return None

    async def fake_enrich(facilities, top_k=5):
        return facilities[:top_k]

    async def fake_profile(auth_header):
        if auth_header == "Bearer valid-test-jwt":
            return {"id": "user-uuid", "phone": "+989123456789", "nickName": "سارا"}
        return None

    monkeypatch.setattr(bot.persu_client, "search_facilities", AsyncMock(side_effect=fake_search))
    monkeypatch.setattr(bot.persu_client, "get_facility_detail", AsyncMock(side_effect=fake_detail))
    monkeypatch.setattr(bot.persu_client, "enrich_facilities", AsyncMock(side_effect=fake_enrich))
    monkeypatch.setattr(bot.persu_client, "get_user_profile", AsyncMock(side_effect=fake_profile))


@pytest.mark.asyncio
async def test_conditional_availability_switches_to_fallback(realistic_mock_backend):
    session = SessionData()
    res = await bot.handle_chat_turn(
        "اگه استخر پارس پره، وگرنه استخر المپیک تهران رو بیار",
        session,
    )
    assert res["intent"] == "conditional_check"
    assert "غیرفعال / تکمیل ظرفیت" in res["reply"]
    assert len(res["facilities"]) == 1
    assert res["facilities"][0]["name"] == "استخر المپیک تهران"


@pytest.mark.asyncio
async def test_direct_named_comparison_without_prior_context(realistic_mock_backend):
    session = SessionData()
    res = await bot.handle_chat_turn(
        "استخر المپیک تهران رو با استخر عمومی مهر مقایسه کن",
        session,
    )
    assert res["intent"] == "compare"
    names = [f["name"] for f in res["facilities"]]
    assert "استخر المپیک تهران" in names
    assert "استخر عمومی مهر" in names
    assert "به‌صرفه‌تر" in res["reply"]


@pytest.mark.asyncio
async def test_multi_intent_search_plus_policy_plus_split_plus_opinion(realistic_mock_backend):
    session = SessionData()
    res = await bot.handle_chat_turn(
        "ارزان‌ترین استخر در تهران کدومه؟ دونگش برای ۵ نفر چقدر میشه و قوانین کنسلی چیه؟ راستی خودت اسکی دوست داری؟",
        session,
    )
    assert res["intent"] == "search"
    assert res["facilities"][0]["name"] == "استخر عمومی مهر"
    assert "قوانین پرسو" in res["reply"]
    assert "60,000" in res["reply"]  # 300,000 / 5
    assert "اسکی" in res["reply"]


@pytest.mark.asyncio
async def test_unsupported_sport_and_transparent_cancel_and_meta_feedback(realistic_mock_backend):
    session = SessionData()

    r_unsp = await bot.handle_chat_turn("پیست اسکی یا پینت بال دارید؟", session)
    assert r_unsp["intent"] == "unsupported_sport"
    assert "ثبت نشده" in r_unsp["reply"]

    r_cancel = await bot.handle_chat_turn("میخوام رزروم رو کنسل کنم", session)
    assert r_cancel["intent"] == "cancel"
    assert "قوانین کنسلی" in r_cancel["reply"]
    assert r_cancel["action"]["type"] == "open_profile"

    r_meta = await bot.handle_chat_turn("چرا اولش نگفتی؟ حواست نیست!", session)
    assert r_meta["intent"] == "meta_feedback"
    assert "پوزش" in r_meta["reply"]


@pytest.mark.asyncio
async def test_authenticated_user_personalization_caches_only_nickname(realistic_mock_backend):
    session = SessionData()
    res = await bot.handle_chat_turn(
        "سلام",
        session,
        authorization_header="Bearer valid-test-jwt",
    )
    assert "سارا" in res["reply"]
    # Security check: raw JWT must NEVER be persisted in session state
    serialized = session.model_dump_json()
    assert "valid-test-jwt" not in serialized
    assert session.last_filters["_auth_name"] == "سارا"