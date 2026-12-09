# tests/test_api.py
import uuid
from unittest.mock import AsyncMock

import httpx
import pytest

import api
import bot
from config import Settings, get_settings
from persu_client import PersuBackendError, UpstreamAuthError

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
    "hours": "۰۸:۰۰ تا ۲۳:۰۰",
    "amenities": ["سونا", "جکوزی"],
}


@pytest.fixture
def mock_api_dependencies(monkeypatch):
    api.session_store._redis = None
    api.session_store._memory_store.clear()

    async def fake_user_profile(auth_header, timeout=None):
        if auth_header == "Bearer token-user-a":
            return {"id": "user-a", "phone": "+989120000001", "nickName": "مریم"}
        if auth_header == "Bearer token-user-b":
            return {"id": "user-b", "phone": "+989120000002", "nickName": "علی"}
        if auth_header == "Bearer expired-token":
            raise UpstreamAuthError("Authentication credentials are invalid or expired.")
        if auth_header == "Bearer upstream-500":
            raise PersuBackendError("Upstream /api/me returned HTTP 500")
        if auth_header == "Bearer upstream-timeout":
            raise PersuBackendError("Timeout")
        raise UpstreamAuthError("Authentication credentials are invalid or expired.")

    monkeypatch.setattr(api.persu_client, "health_check", AsyncMock(return_value=True))
    monkeypatch.setattr(bot.persu_client, "search_facilities", AsyncMock(return_value=[dict(SAMPLE_FACILITY)]))
    monkeypatch.setattr(api.persu_client, "get_user_profile", AsyncMock(side_effect=fake_user_profile))
    monkeypatch.setattr(bot.persu_client, "get_user_profile", AsyncMock(side_effect=fake_user_profile))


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
async def test_readyz_returns_503_when_degraded(mock_api_dependencies, monkeypatch):
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Degraded backend
        monkeypatch.setattr(api.persu_client, "health_check", AsyncMock(return_value=False))
        r_deg_backend = await client.get("/readyz")
        assert r_deg_backend.status_code == 503
        assert r_deg_backend.json()["status"] == "degraded"

        # Healthy backend, degraded Redis
        monkeypatch.setattr(api.persu_client, "health_check", AsyncMock(return_value=True))
        monkeypatch.setattr(api.session_store, "ping", AsyncMock(return_value="degraded"))
        r_deg_redis = await client.get("/readyz")
        assert r_deg_redis.status_code == 503
        assert r_deg_redis.json()["status"] == "degraded"
        assert r_deg_redis.json()["session_store"] == "degraded"


@pytest.mark.asyncio
async def test_startup_fails_in_production_without_redis(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("REDIS_URL", "")
    get_settings.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="REDIS_URL"):
            async with api.lifespan(api.app):
                pass
    finally:
        monkeypatch.delenv("APP_ENV", raising=False)
        monkeypatch.delenv("REDIS_URL", raising=False)
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_session_id_requires_explicit_uuid(mock_api_dependencies):
    assert api.ChatRequest.model_fields["session_id"].is_required()

    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Missing session_id (no "default_user" fallback)
        r_missing = await client.post("/api/chat", json={"message": "سلام"})
        assert r_missing.status_code == 422
        assert r_missing.json()["error"]["code"] == "validation_error"

        # Non-UUID session_id on POST
        r_bad = await client.post(
            "/api/chat",
            json={"session_id": "default_user", "message": "سلام"},
        )
        assert r_bad.status_code == 422
        assert r_bad.json()["error"]["code"] == "validation_error"

        # Non-UUID session_id on DELETE
        r_del_bad = await client.delete(
            "/api/chat/sessions/not-a-uuid",
            headers={"Authorization": "Bearer token-user-a"},
        )
        assert r_del_bad.status_code == 422
        assert r_del_bad.json()["error"]["code"] == "validation_error"


@pytest.mark.asyncio
async def test_chat_api_multi_turn_auth_and_session_isolation(mock_api_dependencies):
    shared_sid = str(uuid.uuid4())
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # User A Turn 1: Authenticated search
        r1 = await client.post(
            "/api/chat",
            json={"session_id": shared_sid, "message": "استخر در تهران"},
            headers={"Authorization": "Bearer token-user-a"},
        )
        assert r1.status_code == 200
        payload1 = r1.json()
        assert payload1["status"] == "success"
        assert payload1["session_id"] == shared_sid
        assert payload1["data"]["intent"] == "search"
        assert payload1["data"]["facilities"][0]["id"] == SAMPLE_FACILITY["id"]

        # IDOR check: User B using the SAME session_id UUID cannot see User A's facilities
        r_b = await client.post(
            "/api/chat",
            json={"session_id": shared_sid, "message": "ساعت کاریش چنده؟"},
            headers={"Authorization": "Bearer token-user-b"},
        )
        assert r_b.status_code == 200
        assert "۰۸:۰۰ تا ۲۳:۰۰" not in r_b.json()["data"]["reply"]

        # IDOR check: User B deleting the SAME session_id does NOT delete User A's session
        r_del_b = await client.delete(
            f"/api/chat/sessions/{shared_sid}",
            headers={"Authorization": "Bearer token-user-b"},
        )
        assert r_del_b.status_code == 204
        assert len((await api.session_store.get(shared_sid, user_id="user-a")).messages) == 2

        # User A Turn 2: Coreference still works in User A's isolated session
        r2 = await client.post(
            "/api/chat",
            json={"session_id": shared_sid, "message": "ساعت کاریش چنده؟"},
            headers={"Authorization": "Bearer token-user-a"},
        )
        assert r2.status_code == 200
        assert "۰۸:۰۰ تا ۲۳:۰۰" in r2.json()["data"]["reply"]

        # User A clears own session via DELETE
        r_del_a = await client.delete(
            f"/api/chat/sessions/{shared_sid}",
            headers={"Authorization": "Bearer token-user-a"},
        )
        assert r_del_a.status_code == 204

        loaded_a = await api.session_store.get(shared_sid, user_id="user-a")
        assert loaded_a.messages == []
        assert loaded_a.last_facilities == []


@pytest.mark.asyncio
async def test_guest_device_id_isolation_on_chat_and_delete(mock_api_dependencies):
    guest_sid = str(uuid.uuid4())
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.post(
            "/api/chat",
            json={"session_id": guest_sid, "message": "استخر در تهران"},
            headers={"x-device-id": "device-1"},
        )
        assert r1.status_code == 200

        # Another device cannot read or delete device-1's guest session
        r_other_post = await client.post(
            "/api/chat",
            json={"session_id": guest_sid, "message": "ساعت کاریش چنده؟"},
            headers={"x-device-id": "device-2"},
        )
        assert r_other_post.status_code == 403

        r_other_del = await client.delete(
            f"/api/chat/sessions/{guest_sid}",
            headers={"x-device-id": "device-2"},
        )
        assert r_other_del.status_code == 403

        r_no_auth_del = await client.delete(f"/api/chat/sessions/{guest_sid}")
        assert r_no_auth_del.status_code == 401

        # Same device can delete its own guest session
        r_own_del = await client.delete(
            f"/api/chat/sessions/{guest_sid}",
            headers={"x-device-id": "device-1"},
        )
        assert r_own_del.status_code == 204


@pytest.mark.asyncio
async def test_auth_401_propagation_and_upstream_5xx_not_401(mock_api_dependencies):
    sid = str(uuid.uuid4())
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Invalid/expired token -> 401 with frontend error contract
        r_401 = await client.post(
            "/api/chat",
            json={"session_id": sid, "message": "سلام"},
            headers={"Authorization": "Bearer expired-token"},
        )
        assert r_401.status_code == 401
        assert r_401.json() == {
            "error": {
                "code": "unauthorized",
                "message": "Authentication credentials are invalid or expired.",
            }
        }

        # Malformed Bearer header -> 401
        r_malformed = await client.post(
            "/api/chat",
            json={"session_id": sid, "message": "سلام"},
            headers={"Authorization": "Token bad"},
        )
        assert r_malformed.status_code == 401
        assert r_malformed.json()["error"]["code"] == "unauthorized"

        # Upstream 500 or timeout -> must NOT return 401
        r_500 = await client.post(
            "/api/chat",
            json={"session_id": sid, "message": "سلام"},
            headers={"Authorization": "Bearer upstream-500"},
        )
        assert r_500.status_code == 503
        assert r_500.json()["error"]["code"] == "upstream_unavailable"

        r_timeout = await client.post(
            "/api/chat",
            json={"session_id": sid, "message": "سلام"},
            headers={"Authorization": "Bearer upstream-timeout"},
        )
        assert r_timeout.status_code == 503
        assert r_timeout.json()["error"]["code"] == "upstream_unavailable"


@pytest.mark.asyncio
async def test_cors_preflight_allows_device_headers(mock_api_dependencies):
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_preflight = await client.options(
            "/api/chat",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type,x-device-id,x-device-info",
            },
        )
        assert r_preflight.status_code == 200
        allowed = r_preflight.headers.get("access-control-allow-headers", "").lower()
        assert "x-device-id" in allowed
        assert "x-device-info" in allowed


@pytest.mark.asyncio
async def test_validation_error_uses_persu_error_envelope(mock_api_dependencies):
    sid = str(uuid.uuid4())
    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_blank = await client.post(
            "/api/chat",
            json={"session_id": sid, "message": "   "},
        )
        assert r_blank.status_code == 400
        err = r_blank.json()
        assert err["error"]["code"] == "validation_error"

        r_too_long = await client.post(
            "/api/chat",
            json={"session_id": sid, "message": "الف" * 1600},
        )
        assert r_too_long.status_code == 400
        assert r_too_long.json()["error"]["code"] == "validation_error"


@pytest.mark.asyncio
async def test_production_disables_public_docs_and_error_reply_leakage(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("REDIS_URL", "redis://redis:6379/2")
    monkeypatch.delenv("LLM_SHOW_ERROR_IN_REPLY", raising=False)
    get_settings.cache_clear()
    try:
        prod_settings = get_settings()
        assert prod_settings.is_production is True
        assert prod_settings.llm_show_error_in_reply is False
        assert Settings().llm_show_error_in_reply is False

        prod_app = api.create_app(prod_settings)
        transport = httpx.ASGITransport(app=prod_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for path in ("/docs", "/redoc", "/openapi.json"):
                resp = await client.get(path)
                assert resp.status_code == 404

            r_root = await client.get("/")
            assert r_root.status_code == 200
            assert "docs" not in r_root.json()

        dev_app = api.create_app(Settings(app_env="development", redis_url=""))
        dev_transport = httpx.ASGITransport(app=dev_app)
        async with httpx.AsyncClient(transport=dev_transport, base_url="http://test") as client:
            assert (await client.get("/docs")).status_code == 200
            assert (await client.get("/openapi.json")).status_code == 200
            r_dev_root = await client.get("/")
            assert r_dev_root.status_code == 200
            assert r_dev_root.json()["docs"] == "/docs"
    finally:
        monkeypatch.delenv("APP_ENV", raising=False)
        monkeypatch.delenv("REDIS_URL", raising=False)
        get_settings.cache_clear()
