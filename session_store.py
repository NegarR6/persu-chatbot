# session_store.py
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import time
from typing import Any, Optional

from pydantic import BaseModel, Field
import redis.asyncio as aioredis

from config import Settings, get_settings

logger = logging.getLogger("persu_chatbot.session")

MAX_STORED_MESSAGES = 12  # Last 6 user-assistant turns
MAX_CONTEXT_FACILITIES = 5
MAX_INDEXED_SESSIONS = 30


def build_session_key(session_id: str, user_id: Optional[str] = None) -> str:
    """Build structurally isolated session storage keys for authenticated users vs guests."""
    clean_uid = (user_id or "").strip()
    if clean_uid:
        return f"chat:session:user:{clean_uid}:{session_id}"
    return f"chat:session:guest:{session_id}"


def build_session_index_key(
    user_id: Optional[str] = None,
    device_id: Optional[str] = None,
) -> Optional[str]:
    """Build per-owner Redis sorted-set key indexing recent conversation IDs."""
    clean_uid = (user_id or "").strip()
    if clean_uid:
        return f"chat:sessions:index:user:{clean_uid}"
    clean_dev = (device_id or "").strip()
    if clean_dev:
        return f"chat:sessions:index:guest:{clean_dev}"
    return None


class SessionData(BaseModel):
    """Structured per-session state stored in Redis (or local dev fallback)."""

    messages: list[dict[str, str]] = Field(default_factory=list)
    last_facilities: list[dict[str, Any]] = Field(default_factory=list)
    last_city: str = ""
    last_sport: str = ""
    last_filters: dict[str, Any] = Field(default_factory=dict)
    device_id: Optional[str] = None
    title: str = ""
    updated_at: str = ""

    def add_turn(self, user_message: str, assistant_reply: str) -> None:
        if not self.title and user_message.strip():
            clean = " ".join(user_message.strip().split())
            self.title = clean[:57] + "..." if len(clean) > 60 else clean
        self.updated_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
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
        self._memory_store: dict[str, tuple[float, str]] = {}
        self._memory_index: dict[str, dict[str, float]] = {}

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

    async def get_existing(
        self,
        session_id: str,
        user_id: Optional[str] = None,
    ) -> Optional[SessionData]:
        if not session_id:
            return None

        storage_key = self._key(session_id, user_id=user_id)
        if self._redis is not None:
            try:
                raw = await self._redis.get(storage_key)
                return SessionData.model_validate_json(raw) if raw else None
            except Exception as exc:
                if self._is_production:
                    raise RuntimeError(f"Redis GET failed in production: {exc}") from exc
                logger.warning("Redis GET failed for key %s; using memory fallback: %s", storage_key, exc)

        self._cleanup_expired_memory()
        entry = self._memory_store.get(storage_key)
        if entry and entry[0] > time.monotonic():
            return SessionData.model_validate_json(entry[1])
        return None

    async def get(self, session_id: str, user_id: Optional[str] = None) -> SessionData:
        existing = await self.get_existing(session_id, user_id=user_id)
        return existing if existing is not None else SessionData()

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
        index_key = build_session_index_key(user_id=user_id, device_id=session.device_id)
        now_ts = time.time()

        if self._redis is not None:
            try:
                await self._redis.set(storage_key, payload, ex=self.ttl_seconds)
                if index_key:
                    await self._redis.zadd(index_key, {session_id: now_ts})
                    await self._redis.zremrangebyrank(index_key, 0, -(MAX_INDEXED_SESSIONS + 1))
                    await self._redis.expire(index_key, self.ttl_seconds)
                return
            except Exception as exc:
                if self._is_production:
                    raise RuntimeError(f"Redis SET failed in production: {exc}") from exc
                logger.warning("Redis SET failed for key %s; saving to memory fallback: %s", storage_key, exc)

        self._cleanup_expired_memory()
        self._memory_store[storage_key] = (time.monotonic() + self.ttl_seconds, payload)
        if index_key:
            bucket = self._memory_index.setdefault(index_key, {})
            bucket[session_id] = now_ts
            if len(bucket) > MAX_INDEXED_SESSIONS:
                oldest = sorted(bucket.items(), key=lambda x: x[1])[:-MAX_INDEXED_SESSIONS]
                for sid, _ in oldest:
                    bucket.pop(sid, None)

    async def list_sessions(
        self,
        *,
        user_id: Optional[str] = None,
        device_id: Optional[str] = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Return newest-first conversation summaries owned by the caller."""
        index_key = build_session_index_key(user_id=user_id, device_id=device_id)
        if not index_key:
            return []

        session_ids: list[str] = []
        if self._redis is not None:
            try:
                session_ids = await self._redis.zrevrange(index_key, 0, max(0, limit - 1))
            except Exception as exc:
                if self._is_production:
                    raise RuntimeError(f"Redis ZREVRANGE failed in production: {exc}") from exc
                logger.warning("Redis ZREVRANGE failed for %s: %s", index_key, exc)
        else:
            self._cleanup_expired_memory()
            bucket = self._memory_index.get(index_key, {})
            session_ids = [
                sid for sid, _ in sorted(bucket.items(), key=lambda x: x[1], reverse=True)[:limit]
            ]

        summaries: list[dict[str, Any]] = []
        stale_ids: list[str] = []
        for sid in session_ids:
            sess = await self.get_existing(sid, user_id=user_id)
            if sess is None or not sess.messages:
                stale_ids.append(sid)
                continue
            if user_id is None and sess.device_id and sess.device_id != device_id:
                continue
            first_user = next((m["content"] for m in sess.messages if m.get("role") == "user"), "")
            last_msg = sess.messages[-1].get("content", "")
            summaries.append(
                {
                    "session_id": sid,
                    "title": sess.title or (first_user[:57] + "..." if len(first_user) > 60 else first_user) or "گفت‌وگو",
                    "updated_at": sess.updated_at,
                    "message_count": len(sess.messages),
                    "preview": last_msg[:100],
                }
            )

        if stale_ids:
            if self._redis is not None:
                try:
                    await self._redis.zrem(index_key, *stale_ids)
                except Exception:
                    pass
            else:
                bucket = self._memory_index.get(index_key, {})
                for sid in stale_ids:
                    bucket.pop(sid, None)

        return summaries

    async def clear(
        self,
        session_id: str,
        user_id: Optional[str] = None,
        device_id: Optional[str] = None,
    ) -> None:
        if not session_id:
            return

        storage_key = self._key(session_id, user_id=user_id)
        index_key = build_session_index_key(user_id=user_id, device_id=device_id)
        if self._redis is not None:
            try:
                await self._redis.delete(storage_key)
                if index_key:
                    await self._redis.zrem(index_key, session_id)
            except Exception as exc:
                logger.warning("Redis DELETE failed for key %s: %s", storage_key, exc)

        self._memory_store.pop(storage_key, None)
        if index_key and index_key in self._memory_index:
            self._memory_index[index_key].pop(session_id, None)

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