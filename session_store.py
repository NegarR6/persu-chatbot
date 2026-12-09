# session_store.py
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

from pydantic import BaseModel, Field
import redis.asyncio as aioredis

from config import Settings, get_settings

logger = logging.getLogger("persu_chatbot.session")

MAX_STORED_MESSAGES = 12  # Last 6 user-assistant turns
MAX_CONTEXT_FACILITIES = 5


def build_session_key(session_id: str, user_id: Optional[str] = None) -> str:
    """Build structurally isolated session storage keys for authenticated users vs guests."""
    clean_uid = (user_id or "").strip()
    if clean_uid:
        return f"chat:session:user:{clean_uid}:{session_id}"
    return f"chat:session:guest:{session_id}"


class SessionData(BaseModel):
    """Structured per-session state stored in Redis (or local dev fallback)."""

    messages: list[dict[str, str]] = Field(default_factory=list)
    last_facilities: list[dict[str, Any]] = Field(default_factory=list)
    last_city: str = ""
    last_sport: str = ""
    last_filters: dict[str, Any] = Field(default_factory=dict)
    device_id: Optional[str] = None

    def add_turn(self, user_message: str, assistant_reply: str) -> None:
        self.messages.append({"role": "user", "content": user_message})
        self.messages.append({"role": "assistant", "content": assistant_reply})
        if len(self.messages) > MAX_STORED_MESSAGES:
            self.messages = self.messages[-MAX_STORED_MESSAGES:]

    def set_facilities(self, facilities: list[dict[str, Any]]) -> None:
        """Keep a compact snapshot of the top matched facilities for O(1) coreference."""
        self.last_facilities = facilities[:MAX_CONTEXT_FACILITIES]

    def format_history_for_llm(self, max_messages: int = 6) -> str:
        recent = self.messages[-max_messages:]
        lines = []
        for item in recent:
            role_fa = "کاربر" if item.get("role") == "user" else "چت‌بات"
            lines.append(f"{role_fa}: {item.get('content', '')}")
        return "\n".join(lines)


class SessionStore:
    """
    Async session storage backed by Redis in production, with explicit
    in-memory fallback allowed ONLY outside production (development/testing).
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        resolved = settings or get_settings()
        self.redis_url = resolved.redis_url.strip()
        self.ttl_seconds = resolved.session_ttl_seconds
        self._is_production = resolved.is_production
        self._redis: Optional[aioredis.Redis] = None
        # Local dev/test store: {scoped_key: (expires_at_monotonic, json_payload)}
        self._memory_store: dict[str, tuple[float, str]] = {}

        if self._is_production and not self.redis_url:
            raise RuntimeError("REDIS_URL must be configured when APP_ENV=production.")

        if self.redis_url:
            self._redis = aioredis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
            )

    def _key(self, session_id: str, user_id: Optional[str] = None) -> str:
        return build_session_key(session_id, user_id=user_id)

    def _cleanup_expired_memory(self) -> None:
        now = time.monotonic()
        expired = [k for k, (exp, _) in self._memory_store.items() if exp <= now]
        for k in expired:
            del self._memory_store[k]

    async def get(self, session_id: str, user_id: Optional[str] = None) -> SessionData:
        if not session_id:
            return SessionData()

        storage_key = self._key(session_id, user_id=user_id)
        if self._redis is not None:
            try:
                raw = await self._redis.get(storage_key)
                if raw:
                    return SessionData.model_validate_json(raw)
                return SessionData()
            except Exception as exc:
                if self._is_production:
                    raise RuntimeError(f"Redis GET failed in production: {exc}") from exc
                logger.warning("Redis GET failed for key %s; using memory fallback: %s", storage_key, exc)

        self._cleanup_expired_memory()
        entry = self._memory_store.get(storage_key)
        if entry and entry[0] > time.monotonic():
            return SessionData.model_validate_json(entry[1])
        return SessionData()

    async def save(
        self,
        session_id: str,
        session: SessionData,
        user_id: Optional[str] = None,
    ) -> None:
        if not session_id:
            return

        storage_key = self._key(session_id, user_id=user_id)
        payload = session.model_dump_json()

        if self._redis is not None:
            try:
                await self._redis.set(storage_key, payload, ex=self.ttl_seconds)
                return
            except Exception as exc:
                if self._is_production:
                    raise RuntimeError(f"Redis SET failed in production: {exc}") from exc
                logger.warning("Redis SET failed for key %s; saving to memory fallback: %s", storage_key, exc)

        self._cleanup_expired_memory()
        self._memory_store[storage_key] = (time.monotonic() + self.ttl_seconds, payload)

    async def clear(self, session_id: str, user_id: Optional[str] = None) -> None:
        if not session_id:
            return

        storage_key = self._key(session_id, user_id=user_id)
        if self._redis is not None:
            try:
                await self._redis.delete(storage_key)
            except Exception as exc:
                logger.warning("Redis DELETE failed for key %s: %s", storage_key, exc)

        self._memory_store.pop(storage_key, None)

    async def ping(self) -> str:
        """Return 'redis', 'memory', or 'degraded' for health reporting."""
        if self._redis is None:
            if get_settings().is_production or self._is_production:
                return "degraded"
            return "memory"
        try:
            await asyncio.wait_for(self._redis.ping(), timeout=1.5)
            return "redis"
        except Exception as exc:
            logger.warning("Redis ping failed: %s", exc)
            return "degraded"

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()


session_store = SessionStore()
