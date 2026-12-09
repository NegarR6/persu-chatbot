# session_store.py
from __future__ import annotations

import logging
import time
from typing import Any, Optional

from pydantic import BaseModel, Field
import redis.asyncio as aioredis

from config import get_settings

logger = logging.getLogger("persu_chatbot.session")

KEY_PREFIX = "persu:chatbot:session:"
MAX_STORED_MESSAGES = 12  # Last 6 user-assistant turns
MAX_CONTEXT_FACILITIES = 5


class SessionData(BaseModel):
    """Structured per-session state stored in Redis (or local fallback)."""

    messages: list[dict[str, str]] = Field(default_factory=list)
    last_facilities: list[dict[str, Any]] = Field(default_factory=list)
    last_city: str = ""
    last_sport: str = ""
    last_filters: dict[str, Any] = Field(default_factory=dict)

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
    Async session storage backed by Redis in production, with automatic
    TTL-based in-memory fallback for local development or Redis outages.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.redis_url = settings.redis_url.strip()
        self.ttl_seconds = settings.session_ttl_seconds
        self._redis: Optional[aioredis.Redis] = None
        # Local fallback: {session_id: (expires_at_monotonic, json_payload)}
        self._memory_store: dict[str, tuple[float, str]] = {}

        if self.redis_url:
            self._redis = aioredis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
            )

    def _key(self, session_id: str) -> str:
        return f"{KEY_PREFIX}{session_id}"

    def _cleanup_expired_memory(self) -> None:
        now = time.monotonic()
        expired = [k for k, (exp, _) in self._memory_store.items() if exp <= now]
        for k in expired:
            del self._memory_store[k]

    async def get(self, session_id: str) -> SessionData:
        if not session_id:
            return SessionData()

        if self._redis is not None:
            try:
                raw = await self._redis.get(self._key(session_id))
                if raw:
                    return SessionData.model_validate_json(raw)
                return SessionData()
            except Exception as exc:
                logger.warning("Redis GET failed for session %s; using memory fallback: %s", session_id, exc)

        self._cleanup_expired_memory()
        entry = self._memory_store.get(session_id)
        if entry and entry[0] > time.monotonic():
            return SessionData.model_validate_json(entry[1])
        return SessionData()

    async def save(self, session_id: str, session: SessionData) -> None:
        if not session_id:
            return

        payload = session.model_dump_json()

        if self._redis is not None:
            try:
                await self._redis.set(self._key(session_id), payload, ex=self.ttl_seconds)
                return
            except Exception as exc:
                logger.warning("Redis SET failed for session %s; saving to memory fallback: %s", session_id, exc)

        self._cleanup_expired_memory()
        self._memory_store[session_id] = (time.monotonic() + self.ttl_seconds, payload)

    async def clear(self, session_id: str) -> None:
        if not session_id:
            return

        if self._redis is not None:
            try:
                await self._redis.delete(self._key(session_id))
            except Exception as exc:
                logger.warning("Redis DELETE failed for session %s: %s", session_id, exc)

        self._memory_store.pop(session_id, None)

    async def ping(self) -> str:
        """Return 'redis', 'memory', or 'degraded' for health reporting."""
        if self._redis is None:
            return "memory"
        try:
            await self._redis.ping()
            return "redis"
        except Exception as exc:
            logger.warning("Redis ping failed: %s", exc)
            return "degraded"


session_store = SessionStore()