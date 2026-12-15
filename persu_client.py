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
MAX_BACKEND_PAGE_SIZE = 100


class PersuBackendError(Exception):
    """Raised when the Persu backend API cannot be reached or returns a 5xx/upstream error."""


class UpstreamAuthError(Exception):
    """Raised when client-supplied Bearer credentials are malformed or rejected (401) by Persu."""


class PersuDomainError(Exception):
    """Structured 4xx domain error returned by Persu backend (e.g. slot_unavailable, invalid_booking)."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        super().__init__(f"[{status_code} {code}] {message}")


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


def _extract_error_envelope(resp: httpx.Response) -> tuple[str, str]:
    try:
        payload = resp.json()
        err = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(err, dict):
            return (
                str(err.get("code") or "backend_error"),
                str(err.get("message") or resp.text[:200]),
            )
    except Exception:
        pass
    return "backend_error", resp.text[:200] or f"HTTP {resp.status_code}"


def _extract_collection_items(payload: Any) -> tuple[list[dict[str, Any]], int, Optional[str]]:
    """
    Support both the new DRF paginated envelope ({count, next, previous, results})
    and legacy {facilities: [...]} during zero-downtime rollouts.
    """
    if not isinstance(payload, dict):
        return [], 0, None

    if isinstance(payload.get("results"), list):
        items = payload["results"]
        count = int(payload.get("count", len(items)))
        next_url = payload.get("next")
        return items, count, next_url

    if isinstance(payload.get("facilities"), list):
        items = payload["facilities"]
        return items, len(items), None

    return [], 0, None


class PersuAPIClient:
    """Async HTTP client for communicating with persu-backend using a pooled httpx.AsyncClient."""

    def __init__(self, client: Optional[httpx.AsyncClient] = None) -> None:
        settings = get_settings()
        self.base_url = settings.backend_base_url
        self.me_timeout = settings.persu_me_timeout
        self.facilities_timeout = settings.persu_facilities_timeout
        self.timeout = httpx.Timeout(
            timeout=settings.persu_http_timeout,
            connect=3.0,
            read=settings.persu_http_timeout,
            write=5.0,
            pool=3.0,
        )
        self.limits = httpx.Limits(max_keepalive_connections=20, max_connections=50)
        self._client: Optional[httpx.AsyncClient] = client
        self._detail_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def set_client(self, client: Optional[httpx.AsyncClient]) -> None:
        self._client = client

    async def startup(self) -> None:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout,
                limits=self.limits,
                headers={"Accept": "application/json"},
            )

    async def shutdown(self) -> None:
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

    @staticmethod
    def _require_bearer(authorization_header: Optional[str]) -> str:
        if not authorization_header:
            raise UpstreamAuthError("Authentication credentials are invalid or expired.")
        auth = authorization_header.strip()
        if not auth.startswith("Bearer ") or not auth[len("Bearer "):].strip():
            raise UpstreamAuthError("Authentication credentials are invalid or expired.")
        return auth

    def _resolve_timeout(self, default_timeout: float, override: Optional[float]) -> float:
        if override is None:
            return default_timeout
        return min(default_timeout, max(0.2, override))

    def _handle_domain_or_upstream_error(self, resp: httpx.Response, context: str) -> None:
        if resp.status_code == 401:
            raise UpstreamAuthError("Authentication credentials are invalid or expired.")
        if 400 <= resp.status_code < 500:
            code, msg = _extract_error_envelope(resp)
            raise PersuDomainError(resp.status_code, code, msg)
        logger.error("Upstream HTTP %s on %s: %s", resp.status_code, context, resp.text[:250])
        raise PersuBackendError(f"Upstream {context} returned HTTP {resp.status_code}")

    async def health_check(self) -> bool:
        """Check liveness of persu-backend via GET /healthz."""
        try:
            client = self._get_client()
            resp = await client.get("/healthz", timeout=2.0)
            return resp.status_code == 200 and resp.json().get("status") == "ok"
        except Exception as exc:
            logger.warning("Persu backend health check failed: %s", exc)
            return False

    # -----------------------------------------------------------------------
    # Facilities (Paginated Search, Detail, and Live Jalali Availability)
    # -----------------------------------------------------------------------

    async def search_facilities(
        self,
        q: str = "",
        city: str = "",
        facility_type: str = "",
        limit: Optional[int] = None,
        page: int = 1,
        page_size: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """
        Query paginated GET /api/facilities using backend filters (`q`, `city`, `type`, `page`, `page_size`).
        Supports both DRF `{count, next, previous, results}` and legacy `{facilities}`.
        Includes a safe fallback if `city` column is blank on scraped records.
        """
        q_clean = q.strip()
        city_clean = city.strip()
        type_clean = facility_type.strip()

        effective_page_size = min(
            MAX_BACKEND_PAGE_SIZE,
            max(1, page_size or limit or MAX_BACKEND_PAGE_SIZE),
        )
        req_timeout = self._resolve_timeout(self.facilities_timeout, timeout)

        params: dict[str, Any] = {"page_size": effective_page_size}
        if page > 1:
            params["page"] = page

        if not q_clean and not city_clean and not type_clean:
            logger.info("Empty search prevented; defaulting to city='تهران'")
            params["city"] = "تهران"
            city_clean = "تهران"
        else:
            if q_clean:
                params["q"] = q_clean
            if city_clean:
                params["city"] = city_clean
            if type_clean:
                params["type"] = type_clean

        async def _fetch(query_params: dict[str, Any]) -> list[dict[str, Any]]:
            try:
                client = self._get_client()
                resp = await client.get("/api/facilities", params=query_params, timeout=req_timeout)
                if resp.status_code == 404 and query_params.get("page", 1) > 1:
                    return []
                resp.raise_for_status()
                payload = resp.json()
            except httpx.HTTPError as exc:
                logger.error("Failed to query /api/facilities (%s): %s", query_params, exc)
                raise PersuBackendError(f"خطا در ارتباط با سرور مجموعه‌های ورزشی: {exc}") from exc

            raw_items, _, _ = _extract_collection_items(payload)
            return [self.normalize_facility(item) for item in raw_items]

        normalized = await _fetch(params)

        # Fallback if backend `city`/`type` SQL filter returned 0 (e.g. Arabic/Persian char variant or blank city column)
        if not normalized and (city_clean or type_clean):
            fallback_q = " ".join(p for p in (q_clean, type_clean, city_clean) if p).strip()
            if fallback_q:
                normalized = await _fetch({"q": fallback_q, "page_size": effective_page_size})
                if city_clean and normalized:
                    norm_city = normalize_text(city_clean)
                    city_filtered = [
                        item
                        for item in normalized
                        if norm_city in normalize_text(f"{item.get('location') or ''} {item.get('city') or ''}")
                    ]
                    if city_filtered:
                        normalized = city_filtered

        self._cache_facilities(normalized)
        if limit is not None and limit > 0:
            return normalized[:limit]
        return normalized

    async def get_facility_detail(
        self,
        facility_id: str,
        session_facilities: Optional[list[dict[str, Any]]] = None,
        timeout: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Fetch full facility details from GET /api/facilities/{facility_id} with TTL cache."""
        target_id = str(facility_id or "").strip()
        if not target_id:
            return None

        now = time.monotonic()
        cached = self._detail_cache.get(target_id)
        if cached and cached[0] > now and cached[1].get("hours") is not None:
            return cached[1]

        req_timeout = self._resolve_timeout(self.facilities_timeout, timeout)
        try:
            client = self._get_client()
            resp = await client.get(f"/api/facilities/{target_id}", timeout=req_timeout)
            if resp.status_code == 200:
                data = self.normalize_facility(resp.json())
                self._detail_cache[target_id] = (now + DETAIL_CACHE_TTL_SECONDS, data)
                return data
            if resp.status_code == 404:
                return None
        except httpx.HTTPError as exc:
            logger.warning("GET /api/facilities/%s failed: %s", target_id, exc)

        # Graceful fallback to cached/session copy if detail endpoint temporarily fails
        if cached and cached[0] > now:
            return cached[1]
        if session_facilities:
            for fac in session_facilities:
                if str(fac.get("id") or "") == target_id:
                    return fac
        return None

    async def get_facility_availability(
        self,
        facility_id: str,
        jalali_date: str,
        sessions: int = 1,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """Query GET /api/facilities/{facility_id}/availability?date=YYYY-MM-DD&sessions=N."""
        req_timeout = self._resolve_timeout(self.facilities_timeout, timeout)
        try:
            client = self._get_client()
            resp = await client.get(
                f"/api/facilities/{facility_id}/availability",
                params={"date": jalali_date, "sessions": max(1, sessions)},
                timeout=req_timeout,
            )
        except httpx.HTTPError as exc:
            logger.error("Failed to fetch availability for %s: %s", facility_id, exc)
            raise PersuBackendError(f"خطا در استعلام سانس‌های خالی: {exc}") from exc

        if resp.status_code == 200:
            return resp.json()
        self._handle_domain_or_upstream_error(resp, "GET /api/facilities/{id}/availability")
        return {}

    # -----------------------------------------------------------------------
    # Reservations & Payments (Authenticated Bearer Endpoints)
    # -----------------------------------------------------------------------

    async def list_reservations(
        self,
        authorization_header: Optional[str],
        *,
        status_filter: Optional[str] = None,
        facility_id: Optional[str] = None,
        jalali_date: Optional[str] = None,
        page: int = 1,
        page_size: int = 10,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """List authenticated user's reservations via GET /api/reservations."""
        auth = self._require_bearer(authorization_header)
        params: dict[str, Any] = {
            "page": max(1, page),
            "page_size": min(MAX_BACKEND_PAGE_SIZE, max(1, page_size)),
        }
        if status_filter:
            params["status"] = status_filter
        if facility_id:
            params["facility"] = facility_id
        if jalali_date:
            params["date"] = jalali_date

        req_timeout = self._resolve_timeout(self.facilities_timeout, timeout)
        try:
            client = self._get_client()
            resp = await client.get(
                "/api/reservations",
                headers={"Authorization": auth},
                params=params,
                timeout=req_timeout,
            )
        except httpx.HTTPError as exc:
            logger.error("Failed to list reservations: %s", exc)
            raise PersuBackendError(f"خطا در دریافت لیست رزروها: {exc}") from exc

        if resp.status_code == 200:
            return resp.json()
        self._handle_domain_or_upstream_error(resp, "GET /api/reservations")
        return {"count": 0, "next": None, "previous": None, "results": []}

    async def create_reservation(
        self,
        authorization_header: Optional[str],
        *,
        facility_id: str,
        jalali_date: str,
        start_time: str,
        sessions: int = 1,
        players: int = 1,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """
        Create a pending_payment reservation via POST /api/reservations.
        Price is calculated strictly server-side; never sent by the chatbot.
        """
        auth = self._require_bearer(authorization_header)
        body = {
            "facility": str(facility_id),
            "date": jalali_date,
            "startTime": start_time,
            "sessions": int(sessions),
            "players": int(players),
        }
        req_timeout = self._resolve_timeout(self.facilities_timeout, timeout)
        try:
            client = self._get_client()
            resp = await client.post(
                "/api/reservations",
                headers={"Authorization": auth},
                json=body,
                timeout=req_timeout,
            )
        except httpx.HTTPError as exc:
            logger.error("Failed to create reservation: %s", exc)
            raise PersuBackendError(f"خطا در ثبت رزرو: {exc}") from exc

        if resp.status_code in (200, 201):
            return resp.json()
        self._handle_domain_or_upstream_error(resp, "POST /api/reservations")
        return {}

    async def cancel_reservation(
        self,
        authorization_header: Optional[str],
        reservation_id: str,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """Cancel a pending/confirmed reservation before its start via POST /api/reservations/{id}/cancel."""
        auth = self._require_bearer(authorization_header)
        req_timeout = self._resolve_timeout(self.facilities_timeout, timeout)
        try:
            client = self._get_client()
            resp = await client.post(
                f"/api/reservations/{reservation_id}/cancel",
                headers={"Authorization": auth},
                timeout=req_timeout,
            )
        except httpx.HTTPError as exc:
            logger.error("Failed to cancel reservation %s: %s", reservation_id, exc)
            raise PersuBackendError(f"خطا در لغو رزرو: {exc}") from exc

        if resp.status_code == 200:
            return resp.json()
        self._handle_domain_or_upstream_error(resp, "POST /api/reservations/{id}/cancel")
        return {}

    async def initiate_payment(
        self,
        authorization_header: Optional[str],
        reservation_id: str,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """Idempotently resume payment session via POST /api/payments/initiate."""
        auth = self._require_bearer(authorization_header)
        req_timeout = self._resolve_timeout(self.facilities_timeout, timeout)
        try:
            client = self._get_client()
            resp = await client.post(
                "/api/payments/initiate",
                headers={"Authorization": auth},
                json={"reservationId": str(reservation_id)},
                timeout=req_timeout,
            )
        except httpx.HTTPError as exc:
            logger.error("Failed to initiate payment for %s: %s", reservation_id, exc)
            raise PersuBackendError(f"خطا در دریافت لینک پرداخت: {exc}") from exc

        if resp.status_code == 200:
            return resp.json()
        self._handle_domain_or_upstream_error(resp, "POST /api/payments/initiate")
        return {}

    async def verify_payment(
        self,
        authorization_header: Optional[str],
        payment_id: str,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """Check server-side payment & reservation state via POST /api/payments/{id}/verify."""
        auth = self._require_bearer(authorization_header)
        req_timeout = self._resolve_timeout(self.facilities_timeout, timeout)
        try:
            client = self._get_client()
            resp = await client.post(
                f"/api/payments/{payment_id}/verify",
                headers={"Authorization": auth},
                timeout=req_timeout,
            )
        except httpx.HTTPError as exc:
            logger.error("Failed to verify payment %s: %s", payment_id, exc)
            raise PersuBackendError(f"خطا در بررسی وضعیت پرداخت: {exc}") from exc

        if resp.status_code == 200:
            return resp.json()
        self._handle_domain_or_upstream_error(resp, "POST /api/payments/{id}/verify")
        return {}

    # -----------------------------------------------------------------------
    # User Profile (/api/me)
    # -----------------------------------------------------------------------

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

        auth = self._require_bearer(authorization_header)
        req_timeout = self._resolve_timeout(self.me_timeout, timeout)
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

    # -----------------------------------------------------------------------
    # Normalization (Zero-Fabrication)
    # -----------------------------------------------------------------------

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

        raw_hours = (
            raw.get("hours")
            if raw.get("hours") is not None
            else (
                raw.get("opening_hours")
                if raw.get("opening_hours") is not None
                else raw.get("openingHours")
            )
        )
        hours = str(raw_hours) if raw_hours is not None else None

        raw_gender = raw.get("gender")
        gender = str(raw_gender) if raw_gender is not None else None

        raw_phone = raw.get("phone")
        phone = str(raw_phone) if raw_phone is not None else None

        raw_amenities = raw.get("amenities")
        amenities = [str(a) for a in raw_amenities] if isinstance(raw_amenities, list) else None

        picture = raw.get("picture") or raw.get("image_url") or None

        known_keys = {
            "id", "name", "type", "location", "availability", "price",
            "rating", "gender", "hours", "phone", "amenities", "picture",
        }
        extra = {k: v for k, v in raw.items() if k not in known_keys}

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