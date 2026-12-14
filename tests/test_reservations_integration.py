# tests/test_reservations_integration.py
from datetime import datetime
import json

import httpx
import pytest

import bot
from jalali_utils import (
    extract_jalali_date,
    extract_sessions_count,
    extract_start_time_hhmm,
    tehran_tz,
)
from persu_client import PersuAPIClient, UpstreamAuthError
from session_store import SessionData

FAC_ID = "0d92ff6c-71c4-5b18-be83-d42db126cfe8"
RES_ID = "8d9a5b2e-6e8b-4f7a-9c3e-2b1a8f0d4c11"
PAY_ID = "9f1a5b2e-6e8b-4f7a-9c3e-2b1a8f0d4c22"


def test_jalali_and_time_extraction_utilities():
    ref = datetime(2026, 12, 13, 10, 0, tzinfo=tehran_tz())  # 1405-09-22
    assert extract_jalali_date("برای ۱۴۰۵/۰۹/۲۵ میخوام", now=ref) == "1405-09-25"
    assert extract_jalali_date("فردا سانس خالی داره؟", now=ref) == "1405-09-23"
    assert extract_jalali_date("امروز ساعت ۲۰", now=ref) == "1405-09-22"
    assert extract_start_time_hhmm("ساعت ۸ شب برای ۲ سانس") == "20:00"
    assert extract_start_time_hhmm("تایم 09:30") == "09:30"
    assert extract_sessions_count("برای ۲ سانس متوالی") == 2
    assert extract_sessions_count("۲۰ سانس میخوام", max_sessions=12) == 12


@pytest.mark.asyncio
async def test_live_availability_inquiry_shows_open_slots_and_quick_replies(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/facilities":
            return httpx.Response(
                200,
                json={
                    "count": 1,
                    "next": None,
                    "previous": None,
                    "results": [
                        {
                            "id": FAC_ID,
                            "name": "زمین فوتبال نمونه",
                            "type": "فوتبال",
                            "location": "تهران",
                            "price": 150000.0,
                            "availability": True,
                        }
                    ],
                },
            )
        if request.url.path == f"/api/facilities/{FAC_ID}/availability":
            assert request.url.params.get("date") == "1405-09-25"
            assert request.url.params.get("sessions") == "2"
            return httpx.Response(
                200,
                json={
                    "facility": {"id": FAC_ID, "name": "زمین فوتبال نمونه"},
                    "date": "1405-09-25",
                    "gregorianDate": "2026-12-16",
                    "timezone": "Asia/Tehran",
                    "sessions": 2,
                    "durationMinutes": 120,
                    "pricePerSession": 150000.0,
                    "totalPrice": 300000.0,
                    "slots": [
                        {"start": "10:00", "end": "12:00", "available": True},
                        {"start": "12:00", "end": "14:00", "available": False},
                        {"start": "16:00", "end": "18:00", "available": True},
                    ],
                },
            )
        return httpx.Response(404)

    mock_http = httpx.AsyncClient(base_url="http://backend.local", transport=httpx.MockTransport(handler))
    test_client = PersuAPIClient(client=mock_http)
    monkeypatch.setattr(bot, "persu_client", test_client)

    session = SessionData()
    try:
        res = await bot.handle_chat_turn(
            "سانس خالی زمین فوتبال نمونه تاریخ ۱۴۰۵-۰۹-۲۵ برای ۲ سانس چیا هست؟",
            session,
        )
        assert res["intent"] == "availability"
        assert "10:00 تا 12:00" in res["reply"]
        assert "16:00 تا 18:00" in res["reply"]
        assert "12:00 تا 14:00" not in res["reply"]
        assert "300,000" in res["reply"]
        assert any("رزرو زمین فوتبال نمونه تاریخ 1405-09-25 ساعت 10:00" in qr for qr in res["quick_replies"])
    finally:
        await test_client.shutdown()


@pytest.mark.asyncio
async def test_authenticated_reservation_create_payment_resume_verify_and_cancel(monkeypatch):
    posted_bodies: list[dict] = []
    payment_is_paid = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal payment_is_paid
        if request.url.path == "/api/me":
            return httpx.Response(200, json={"user": {"id": "u-1", "nickName": "نگار"}})
        if request.url.path == "/api/facilities":
            return httpx.Response(
                200,
                json={
                    "count": 1,
                    "next": None,
                    "previous": None,
                    "results": [
                        {
                            "id": FAC_ID,
                            "name": "زمین فوتبال نمونه",
                            "type": "فوتبال",
                            "location": "تهران",
                            "price": 150000.0,
                            "availability": True,
                        }
                    ],
                },
            )
        if request.url.path == "/api/reservations" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            posted_bodies.append(body)
            return httpx.Response(
                201,
                json={
                    "reservation": {
                        "id": RES_ID,
                        "status": "pending_payment",
                        "statusDisplay": "Pending payment",
                        "facility": {"id": FAC_ID, "name": "زمین فوتبال نمونه"},
                        "date": body["date"],
                        "startTime": body["startTime"],
                        "endTime": "20:00",
                        "sessions": body["sessions"],
                        "players": body["players"],
                        "pricePerSession": 150000.0,
                        "totalPrice": 300000.0,
                        "paymentStatus": "initiated",
                        "paymentId": PAY_ID,
                        "canCancel": True,
                    },
                    "payment": {
                        "id": PAY_ID,
                        "gateway": "mock",
                        "authority": "mock-auth-123",
                        "amount": 300000.0,
                        "status": "initiated",
                    },
                    "paymentUrl": "https://persu.fpna.ir/payment?authority=mock-auth-123",
                },
            )
        if request.url.path == "/api/payments/initiate" and request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "reservation": {
                        "id": RES_ID,
                        "status": "confirmed" if payment_is_paid else "pending_payment",
                        "facility": {"id": FAC_ID, "name": "زمین فوتبال نمونه"},
                        "date": "1405-09-25",
                        "startTime": "18:00",
                        "endTime": "20:00",
                        "totalPrice": 300000.0,
                    },
                    "payment": {
                        "id": PAY_ID,
                        "authority": "mock-auth-123",
                        "amount": 300000.0,
                        "status": "paid" if payment_is_paid else "initiated",
                    },
                    "paymentUrl": "" if payment_is_paid else "https://persu.fpna.ir/payment?authority=mock-auth-123",
                },
            )
        if request.url.path == f"/api/payments/{PAY_ID}/verify" and request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "payment": {"id": PAY_ID, "status": "paid"},
                    "reservation": {
                        "id": RES_ID,
                        "status": "confirmed",
                        "facility": {"id": FAC_ID, "name": "زمین فوتبال نمونه"},
                        "date": "1405-09-25",
                        "startTime": "18:00",
                    },
                },
            )
        if request.url.path == f"/api/reservations/{RES_ID}/cancel" and request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "id": RES_ID,
                    "status": "cancelled",
                    "facility": {"id": FAC_ID, "name": "زمین فوتبال نمونه"},
                    "date": "1405-09-25",
                    "startTime": "18:00",
                    "endTime": "20:00",
                    "paymentStatus": "paid",
                    "canCancel": False,
                },
            )
        return httpx.Response(404)

    mock_http = httpx.AsyncClient(base_url="http://backend.local", transport=httpx.MockTransport(handler))
    test_client = PersuAPIClient(client=mock_http)
    monkeypatch.setattr(bot, "persu_client", test_client)

    session = SessionData()
    auth = "Bearer valid-jwt"
    try:
        # 1. Create pending_payment reservation
        r_book = await bot.handle_chat_turn(
            "رزرو زمین فوتبال نمونه تاریخ ۱۴۰۵-۰۹-۲۵ ساعت ۱۸ برای ۲ سانس ۶ نفر",
            session,
            authorization_header=auth,
            user_profile={"id": "u-1", "nickName": "نگار"},
        )
        assert r_book["intent"] == "book"
        assert r_book["booking_status"] == "pending_payment"
        assert r_book["action"]["type"] == "open_payment"
        assert "authority=mock-auth-123" in r_book["action"]["url"]
        assert r_book["invoice"]["total_price"] == 300000.0
        assert r_book["invoice"]["hold_ttl_minutes"] == 15
        # Security: chatbot must NEVER send client-calculated price/totalPrice
        assert len(posted_bodies) == 1
        assert "price" not in posted_bodies[0]
        assert "totalPrice" not in posted_bodies[0]
        assert posted_bodies[0]["sessions"] == 2
        assert posted_bodies[0]["players"] == 6

        # 2. Resume payment when already paid -> backend omits paymentUrl, chatbot omits open_payment action
        payment_is_paid = True
        r_resume = await bot.handle_chat_turn(
            "لینک پرداختم رو بده",
            session,
            authorization_header=auth,
            user_profile={"id": "u-1", "nickName": "نگار"},
        )
        assert r_resume["action"] is None
        assert "نیازی به پرداخت مجدد نیست" in r_resume["reply"]

        # 3. Verify payment status
        r_verify = await bot.handle_chat_turn(
            "وضعیت پرداختم چطور شد؟",
            session,
            authorization_header=auth,
            user_profile={"id": "u-1", "nickName": "نگار"},
        )
        assert "تاییدشده" in r_verify["reply"]
        assert "پرداخت‌شده" in r_verify["reply"]

        # 4. Cancel paid reservation -> cancels cleanly & transparently warns about no auto-refund
        r_cancel = await bot.handle_chat_turn(
            "لغو این رزرو",
            session,
            authorization_header=auth,
            user_profile={"id": "u-1", "nickName": "نگار"},
        )
        assert r_cancel["booking_status"] == "cancelled"
        assert "لغو" in r_cancel["reply"]
        assert "بازپرداخت خودکار انجام نمی‌شود" in r_cancel["reply"]
    finally:
        await test_client.shutdown()


@pytest.mark.asyncio
async def test_slot_unavailable_409_fetches_alternative_open_slots(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/reservations" and request.method == "POST":
            return httpx.Response(
                409,
                json={"error": {"code": "slot_unavailable", "message": "The requested time slot is no longer available."}},
            )
        if request.url.path == f"/api/facilities/{FAC_ID}/availability":
            return httpx.Response(
                200,
                json={
                    "date": "1405-09-25",
                    "sessions": 1,
                    "totalPrice": 150000.0,
                    "slots": [
                        {"start": "18:00", "end": "19:00", "available": False},
                        {"start": "19:00", "end": "20:00", "available": True},
                    ],
                },
            )
        return httpx.Response(404)

    mock_http = httpx.AsyncClient(base_url="http://backend.local", transport=httpx.MockTransport(handler))
    test_client = PersuAPIClient(client=mock_http)
    monkeypatch.setattr(bot, "persu_client", test_client)

    session = SessionData()
    session.set_facilities([{"id": FAC_ID, "name": "زمین فوتبال نمونه", "availability": True, "price": 150000.0}])
    try:
        res = await bot.handle_chat_turn(
            "اولی رو تاریخ ۱۴۰۵-۰۹-۲۵ ساعت ۱۸ رزرو کن",
            session,
            authorization_header="Bearer valid-jwt",
            user_profile={"id": "u-1", "nickName": "نگار"},
        )
        assert res["booking_status"] == "slot_unavailable"
        assert "قبلاً رزرو شده" in res["reply"]
        assert "19:00 تا 20:00" in res["reply"]
    finally:
        await test_client.shutdown()


@pytest.mark.asyncio
async def test_reservation_401_propagates_upstream_auth_error(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"code": "unauthorized", "message": "Expired"}})

    mock_http = httpx.AsyncClient(base_url="http://backend.local", transport=httpx.MockTransport(handler))
    test_client = PersuAPIClient(client=mock_http)
    monkeypatch.setattr(bot, "persu_client", test_client)

    session = SessionData()
    try:
        with pytest.raises(UpstreamAuthError):
            await bot.handle_chat_turn(
                "لیست رزروهای من",
                session,
                authorization_header="Bearer expired-jwt",
                user_profile={"id": "u-1", "nickName": "نگار"},
            )
    finally:
        await test_client.shutdown()