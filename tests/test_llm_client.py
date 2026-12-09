# tests/test_llm_client.py
import uuid

import httpx
import pytest

import api
import bot
from config import get_settings
from llm_client import CloudflareLLMClient
from session_store import SessionData


def _mock_httpx_response(status_code: int, json_body: dict) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        json=json_body,
        request=httpx.Request("POST", "https://api.cloudflare.com/test"),
    )


@pytest.mark.asyncio
async def test_cloudflare_quota_exhausted_surfaces_clear_error_in_reply(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok-123")
    monkeypatch.setenv("LLM_STRICT_ERROR", "false")
    monkeypatch.setenv("LLM_SHOW_ERROR_IN_REPLY", "true")
    get_settings.cache_clear()

    async def fake_post(self, url, headers=None, json=None):
        return _mock_httpx_response(
            429,
            {
                "success": False,
                "errors": [
                    {
                        "code": 4006,
                        "message": "You have used up your daily free allocation of 10,000 neurons.",
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    session = SessionData()
    res = await bot.handle_chat_turn("سلام", session)

    assert res["llm_status"]["status"] == "quota_exhausted"
    assert res["llm_status"]["error_code"] == "llm_quota_exhausted"
    assert "llm_quota_exhausted" in res["reply"]
    assert "سهمیه" in res["reply"]
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_cloudflare_strict_error_returns_http_429(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok-123")
    monkeypatch.setenv("LLM_STRICT_ERROR", "true")
    get_settings.cache_clear()

    orig_post = httpx.AsyncClient.post

    async def fake_post(self, url, *args, **kwargs):
        if "api.cloudflare.com" in str(url):
            return _mock_httpx_response(
                429,
                {
                    "success": False,
                    "errors": [
                        {
                            "code": 4006,
                            "message": "daily free allocation of 10,000 neurons",
                        }
                    ],
                },
            )
        return await orig_post(self, url, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    api.session_store._redis = None

    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/api/chat", json={"session_id": str(uuid.uuid4()), "message": "سلام"})
        assert resp.status_code == 429
        assert resp.json()["error"]["code"] == "llm_quota_exhausted"
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_cloudflare_successful_json_extraction(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok-123")
    get_settings.cache_clear()

    async def fake_post(self, url, headers=None, json=None):
        return _mock_httpx_response(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": '```json\n{"intent": "chat", "sport": "", "city": ""}\n```'
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    client = CloudflareLLMClient()
    parsed, st = await client.extract_json_intent("sys", "سلام")

    assert st.status == "ok"
    assert parsed["intent"] == "chat"
    get_settings.cache_clear()