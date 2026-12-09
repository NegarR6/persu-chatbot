# persu_client.py
from __future__ import annotations

import logging
import time
from typing import Any, Optional

import httpx
from pydantic import BaseModel, ConfigDict

from config import get_settings
from policies import normalize_text

logger = logging.getLogger("persu_chatbot.client")

DETAIL_CACHE_TTL_SECONDS = 300  # 5 minutes


class PersuBackendError(Exception):
    """Raised when the Persu backend API cannot be reached or returns a 5xx/upstream error."""


class UpstreamAuthError(Exception):
    """Raised when client-supplied Bearer credentials are malformed or rejected (401) by /api/me."""


class NormalizedFacility(BaseModel):
    """Normalized Persu facility schema with None for absent/unknown backend fields."""

    model_config = ConfigDict(extra="allow")

    id: str = ""
    name: str = ""
    type: Optional[str] = None
    location: Optional[str] = None
    availability: Optional[bool] = None
    price: Optional[float | int] = None
    rating: Optional[float] = None
    gender: Optional[str] = None
    hours: Optional[str] = None
    phone: Optional[str] = None
    amenities: Optional[list[str]] = None
    picture: Optional[str] = None


def _parse_optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class PersuAPIClient:
    """Async HTTP client for communicating with persu-backend using a pooled httpx.AsyncClient."""

    def __init__(self, client: Optional[httpx.AsyncClient] = None) -> None:
        settings = get_settings()
        self.base_url = settings.backend_base_url
        self.me_timeout = settings.persu_me_timeout
        self.facilities_timeout = settings.persu_facilities_timeout
        self.timeout = httpx.Timeout(
            timeout=settings.persu_http_timeout,
            connect=2.0,
            read=5.0,
            write=3.0,
            pool=2.0,
        )
        self.limits = httpx.Limits(max_keepalive_connections=20, max_connections=50)
        self._client: Optional[httpx.AsyncClient] = client
        # In-memory TTL cache for facility payloads populated from GET /api/facilities
        self._detail_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def set_client(self, client: Optional[httpx.AsyncClient]) -> None:
        self._client = client

    async def startup(self) -> None:
        """Initialize the shared pooled httpx.AsyncClient for this worker."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout,
                limits=self.limits,
                headers={"Accept": "application/json"},
            )

    async def shutdown(self) -> None:
        """Close the shared httpx.AsyncClient cleanly on worker shutdown."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout,
                limits=self.limits,
                headers={"Accept": "application/json"},
            )
        return self._client

    def _cache_facilities(self, facilities: list[dict[str, Any]]) -> None:
        expires_at = time.monotonic() + DETAIL_CACHE_TTL_SECONDS
        for item in facilities:
            fid = str(item.get("id") or "")
            if fid:
                self._detail_cache[fid] = (expires_at, item)

    async def health_check(self) -> bool:
        """Check liveness of persu-backend via GET /healthz."""
        try:
            client = self._get_client()
            resp = await client.get("/healthz", timeout=2.0)
            return resp.status_code == 200 and resp.json().get("status") == "ok"
        except Exception as exc:
            logger.warning("Persu backend health check failed: %s", exc)
            return False

    async def search_facilities(
        self,
        q: str = "",
        city: str = "",
        facility_type: str = "",
        limit: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """
        Query GET /api/facilities using ONLY the supported `q` query parameter,
        then apply local Persian-normalized filtering for `city` and `facility_type`.
        """
        q_clean = q.strip()
        city_clean = city.strip()
        type_clean = facility_type.strip()

        # Empty-search guard: never send ignored `city`/`type` params or trigger an unfiltered dump.
        if not q_clean and not city_clean and not type_clean:
            logger.info("Empty search prevented; defaulting to q='تهران' with local location filter")
            backend_q = "تهران"
            city_clean = "تهران"
        else:
            backend_q = q_clean or type_clean or city_clean

        params: dict[str, str] = {"q": backend_q}
        req_timeout = (
            min(self.facilities_timeout, max(0.2, timeout))
            if timeout is not None
            else self.facilities_timeout
        )

        try:
            client = self._get_client()
            resp = await client.get("/api/facilities", params=params, timeout=req_timeout)
            resp.raise_for_status()
            payload = resp.json()
        except httpx.HTTPError as exc:
            logger.error("Failed to query /api/facilities (%s): %s", params, exc)
            raise PersuBackendError(f"خطا در ارتباط با سرور مجموعه‌های ورزشی: {exc}") from exc

        facilities = payload.get("facilities", [])
        if not isinstance(facilities, list):
            return []

        normalized = [self.normalize_facility(item) for item in facilities]
        self._cache_facilities(normalized)

        filtered = normalized
        if city_clean:
            norm_city = normalize_text(city_clean)
            filtered = [
                item
                for item in filtered
                if norm_city in normalize_text(f"{item.get('location') or ''} {item.get('city') or ''}")
            ]

        if type_clean:
            norm_type = normalize_text(type_clean)
            filtered = [
                item
                for item in filtered
                if norm_type in normalize_text(f"{item.get('type') or ''} {item.get('name') or ''}")
            ]

        if limit is not None and limit > 0:
            return filtered[:limit]
        return filtered

    async def get_facility_detail(
        self,
        facility_id: str,
        session_facilities: Optional[list[dict[str, Any]]] = None,
        timeout: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """
        Resolve facility details locally from session-cached search results or TTL cache,
        falling back to GET /api/facilities only if needed (never calls /api/facilities/{id}).
        """
        target_id = str(facility_id or "").strip()
        if not target_id:
            return None

        if session_facilities:
            for fac in session_facilities:
                if str(fac.get("id") or "") == target_id:
                    return fac

        now = time.monotonic()
        cached = self._detail_cache.get(target_id)
        if cached and cached[0] > now:
            return cached[1]

        req_timeout = (
            min(self.facilities_timeout, max(0.2, timeout))
            if timeout is not None
            else self.facilities_timeout
        )
        try:
            client = self._get_client()
            resp = await client.get("/api/facilities", timeout=req_timeout)
            resp.raise_for_status()
            payload = resp.json()
        except httpx.HTTPError as exc:
            logger.warning("Fallback GET /api/facilities failed for id %s: %s", target_id, exc)
            return None

        facilities = payload.get("facilities", [])
        if not isinstance(facilities, list):
            return None

        normalized = [self.normalize_facility(item) for item in facilities]
        self._cache_facilities(normalized)
        for item in normalized:
            if item.get("id") == target_id:
                return item
        return None

    async def get_user_profile(
        self,
        authorization_header: Optional[str],
        timeout: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """
        Validate a client's Bearer JWT against GET /api/me and return their profile.
        - Returns None only when no Authorization header is provided (guest).
        - Raises UpstreamAuthError on malformed Bearer headers or HTTP 401 from /api/me.
        - Raises PersuBackendError on network errors, timeouts, or 5xx responses (never 401).
        """
        if authorization_header is None:
            return None

        auth = authorization_header.strip()
        if not auth.startswith("Bearer ") or not auth[len("Bearer ") :].strip():
            raise UpstreamAuthError("Authentication credentials are invalid or expired.")

        req_timeout = (
            min(self.me_timeout, max(0.2, timeout))
            if timeout is not None
            else self.me_timeout
        )
        try:
            client = self._get_client()
            resp = await client.get(
                "/api/me",
                headers={"Authorization": auth},
                timeout=req_timeout,
            )
        except httpx.HTTPError as exc:
            logger.warning("Failed to verify user token via /api/me: %s", exc)
            raise PersuBackendError(f"Failed to verify user token via /api/me: {exc}") from exc

        if resp.status_code == 401:
            raise UpstreamAuthError("Authentication credentials are invalid or expired.")
        if resp.status_code == 200:
            payload = resp.json()
            user = payload.get("user") if isinstance(payload, dict) else None
            return user if isinstance(user, dict) else None

        logger.warning("Unexpected HTTP %s from /api/me", resp.status_code)
        raise PersuBackendError(f"Upstream /api/me returned HTTP {resp.status_code}")

    @staticmethod
    def normalize_facility(raw: dict[str, Any]) -> dict[str, Any]:
        """
        Normalize backend facility payload while keeping absent/unknown fields as None
        so downstream logic never fabricates availability, price, rating, hours, phone, or amenities.
        """
        price = _parse_optional_float(raw.get("price"))
        if price is None and raw.get("price_irr") is not None:
            irr = _parse_optional_float(raw.get("price_irr"))
            if irr is not None and irr > 0:
                price = irr / 10.0

        rating = _parse_optional_float(raw.get("rating"))

        raw_avail = raw.get("availability")
        availability = bool(raw_avail) if raw_avail is not None else None

        raw_hours = raw.get("hours") if raw.get("hours") is not None else raw.get("opening_hours")
        hours = str(raw_hours) if raw_hours is not None else None

        raw_gender = raw.get("gender")
        gender = str(raw_gender) if raw_gender is not None else None

        raw_phone = raw.get("phone")
        phone = str(raw_phone) if raw_phone is not None else None

        raw_amenities = raw.get("amenities")
        amenities = [str(a) for a in raw_amenities] if isinstance(raw_amenities, list) else None

        picture = raw.get("picture") or raw.get("image_url") or None

        extra = {
            k: v
            for k, v in raw.items()
            if k
            not in {
                "id",
                "name",
                "type",
                "location",
                "availability",
                "price",
                "rating",
                "gender",
                "hours",
                "phone",
                "amenities",
                "picture",
            }
        }
        model = NormalizedFacility(
            id=str(raw.get("id", "")),
            name=str(raw.get("name", "")),
            type=str(raw["type"]) if raw.get("type") is not None else None,
            location=str(raw["location"]) if raw.get("location") is not None else None,
            availability=availability,
            price=price,
            rating=rating,
            gender=gender,
            hours=hours,
            phone=phone,
            amenities=amenities,
            picture=str(picture) if picture is not None else None,
            **extra,
        )
        return model.model_dump()


PersuClient = PersuAPIClient
persu_client = PersuAPIClient()
