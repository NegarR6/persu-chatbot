# tests/test_api.py
import httpx
import pytest
from unittest.mock import AsyncMock

import api
import bot

SAMPLE_FACILITY = {
    "id": "11111111-1111-1111-1111-111111111111",
    "name": "استخر المپیک تهران",
    "description": "استخر سرپوشیده ۵۰ متری در ونک",
    "category": "Swimming",
    "type": "استخر المپیک",
    "location": "تهران، ونک",
    "city": "تهران",
    "price": 350000.0,
    "picture": "https://example.com/pool.jpg",
    "rating": 4.7,
    "availability": True,
    "opening_hours": "۰۸:۰۰ تا ۲۳:۰۰",
    "amenities": ["سونا", "جکوزی"],
}


@pytest.fixture
def mock_api_dependencies(monkeypatch):
    api.session_store._redis = None
    api.session_store._memory_store.clear()

    monkeypatch.setattr(api.persu_client, "health_check", AsyncMock(return_value=True))
    monkeypatch.setattr(bot.persu_client, "search_facilities", AsyncMock(return_value=[dict(SAMPLE_FACILITY)]))
    monkeypatch.setattr(bot.persu_client, "enrich_facilities", AsyncMock(return_value=[dict(SAMPLE_FACILITY)]))
    monkeypatch.setattr(bot.persu_client, "get_facility_detail", AsyncMock(return_value=dict(SAMPLE_FACILITY)))
    monkeypatch.setattr(
        bot.persu_client,
        "get_user_profile",
        AsyncMock(return_value={"id": "u-1", "phone": "+989120000000", "nickName": "مریم"}),
    )


@pytest.mark.asyncio
async def test_healthz_and_readyz_endpoints(mock_api_dependencies):
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_health = await client.get("/healthz")
        assert r_health.status_code == 200
        assert r_health.json() == {"status": "ok"}

        r_ready = await client.get("/readyz")
        assert r_ready.status_code == 200
        body = r_ready.json()
        assert body["status"] == "ok"
        assert body["backend_connected"] is True
        assert body["session_store"] == "memory"


@pytest.mark.asyncio
async def test_chat_api_multi_turn_auth_and_session_reset(mock_api_dependencies):
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Turn 1: Authenticated search
        r1 = await client.post(
            "/api/chat",
            json={"session_id": "sess-api-1", "message": "استخر در تهران"},
            headers={"Authorization": "Bearer test-jwt-token"},
        )
        assert r1.status_code == 200
        payload1 = r1.json()
        assert payload1["status"] == "success"
        assert payload1["session_id"] == "sess-api-1"
        assert payload1["data"]["intent"] == "search"
        assert payload1["data"]["facilities"][0]["id"] == SAMPLE_FACILITY["id"]

        # Turn 2: Coreference using persisted session
        r2 = await client.post(
            "/api/chat",
            json={"session_id": "sess-api-1", "message": "ساعت کاریش چنده؟"},
            headers={"Authorization": "Bearer test-jwt-token"},
        )
        assert r2.status_code == 200
        assert "۰۸:۰۰ تا ۲۳:۰۰" in r2.json()["data"]["reply"]

        # Turn 3: Clear session via DELETE
        r_del = await client.delete("/api/chat/sessions/sess-api-1")
        assert r_del.status_code == 204

        # Verify session is actually empty after DELETE
        loaded = await api.session_store.get("sess-api-1")
        assert loaded.messages == []
        assert loaded.last_facilities == []


@pytest.mark.asyncio
async def test_validation_error_uses_persu_error_envelope(mock_api_dependencies):
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_blank = await client.post(
            "/api/chat",
            json={"session_id": "sess-err", "message": "   "},
        )
        assert r_blank.status_code == 400
        err = r_blank.json()
        assert err["error"]["code"] == "validation_error"

        r_too_long = await client.post(
            "/api/chat",
            json={"session_id": "sess-err", "message": "الف" * 1600},
        )
        assert r_too_long.status_code == 400
        assert r_too_long.json()["error"]["code"] == "validation_error"