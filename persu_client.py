# persu_client.py
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

import httpx

from config import get_settings

logger = logging.getLogger("persu_chatbot.client")

DETAIL_CACHE_TTL_SECONDS = 300  # 5 minutes


class PersuBackendError(Exception):
    """Raised when the Persu backend API cannot be reached or returns an error."""


class PersuAPIClient:
    """Async HTTP client for communicating with persu-backend."""

    def __init__(self) -> None:
        settings = get_settings()
        self.base_url = settings.backend_base_url
        self.timeout = httpx.Timeout(settings.persu_http_timeout, connect=5.0)
        # In-memory TTL cache for facility detail payloads: {facility_id: (expires_at, data)}
        self._detail_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def _build_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
            headers={"Accept": "application/json"},
        )

    async def health_check(self) -> bool:
        """Check liveness of persu-backend via GET /healthz."""
        try:
            async with self._build_client() as client:
                resp = await client.get("/healthz")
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
    ) -> list[dict[str, Any]]:
        """
        Query GET /api/facilities with q, city, and type parameters.
        Note: Always prefer passing city and/or type so Django filters in SQL
        before running Python fuzzy search over 9,000+ rows.
        """
        params: dict[str, str] = {}
        if q.strip():
            params["q"] = q.strip()
        if city.strip():
            params["city"] = city.strip()
        if facility_type.strip():
            params["type"] = facility_type.strip()

        # Safety guard: prevent accidental full-table fetch of 9,000+ records
        if not params:
            logger.info("Empty search prevented; defaulting to city='تهران'")
            params["city"] = "تهران"

        try:
            async with self._build_client() as client:
                resp = await client.get("/api/facilities", params=params)
                resp.raise_for_status()
                payload = resp.json()
        except httpx.HTTPError as exc:
            logger.error("Failed to query /api/facilities (%s): %s", params, exc)
            raise PersuBackendError(f"خطا در ارتباط با سرور مجموعه‌های ورزشی: {exc}") from exc

        facilities = payload.get("facilities", [])
        if not isinstance(facilities, list):
            return []

        normalized = [self.normalize_facility(item) for item in facilities]
        if limit is not None and limit > 0:
            return normalized[:limit]
        return normalized

    async def get_facility_detail(self, facility_id: str) -> Optional[dict[str, Any]]:
        """Fetch full metadata for a single facility from GET /api/facilities/{id} with TTL cache."""
        if not facility_id:
            return None

        now = time.monotonic()
        cached = self._detail_cache.get(facility_id)
        if cached and cached[0] > now:
            return cached[1]

        try:
            async with self._build_client() as client:
                resp = await client.get(f"/api/facilities/{facility_id}")
                if resp.status_code == 404:
                    return None
                resp.raise_for_status()
                data = self.normalize_facility(resp.json())
                self._detail_cache[facility_id] = (now + DETAIL_CACHE_TTL_SECONDS, data)
                return data
        except httpx.HTTPError as exc:
            logger.warning("Failed to fetch detail for facility %s: %s", facility_id, exc)
            return None

    async def enrich_facilities(
        self,
        facilities: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Fetch full details (gender, amenities, opening_hours, phone, address)
        in parallel ONLY for the top_k facilities to avoid N+1 latency.
        """
        targets = facilities[:top_k]
        if not targets:
            return []

        tasks = [self.get_facility_detail(str(f["id"])) for f in targets]
        details = await asyncio.gather(*tasks, return_exceptions=True)

        enriched: list[dict[str, Any]] = []
        for base_item, detail in zip(targets, details):
            if isinstance(detail, dict) and detail:
                merged = {**base_item, **detail}
                enriched.append(merged)
            else:
                enriched.append(base_item)
        return enriched

    async def get_user_profile(self, authorization_header: Optional[str]) -> Optional[dict[str, Any]]:
        """
        Validate a user's Bearer JWT against GET /api/me and return their profile.
        Returns None for guest users or invalid/expired tokens.
        """
        if not authorization_header or not authorization_header.startswith("Bearer "):
            return None

        try:
            async with self._build_client() as client:
                resp = await client.get(
                    "/api/me",
                    headers={"Authorization": authorization_header},
                )
                if resp.status_code == 200:
                    return resp.json().get("user")
                return None
        except httpx.HTTPError as exc:
            logger.warning("Failed to verify user token via /api/me: %s", exc)
            return None

    @staticmethod
    def normalize_facility(raw: dict[str, Any]) -> dict[str, Any]:
        """
        Preserve the exact Persu Facility schema while ensuring safe numeric types
        for price/rating and safe defaults for optional detail fields.
        """
        price_val = raw.get("price")
        try:
            numeric_price = float(price_val) if price_val is not None else 0.0
        except (TypeError, ValueError):
            numeric_price = 0.0

        # If price is 0 but price_irr exists (in Rials), convert Rials -> Toman as fallback
        price_irr = raw.get("price_irr")
        if numeric_price <= 0 and isinstance(price_irr, (int, float)) and price_irr > 0:
            numeric_price = float(price_irr) / 10.0

        rating_val = raw.get("rating")
        try:
            numeric_rating = float(rating_val) if rating_val is not None else 0.0
        except (TypeError, ValueError):
            numeric_rating = 0.0

        item = dict(raw)
        item["id"] = str(raw.get("id", ""))
        item["price"] = numeric_price
        item["rating"] = numeric_rating
        item["availability"] = bool(raw.get("availability", True))
        item["picture"] = raw.get("picture") or raw.get("image_url") or ""
        item.setdefault("sports", [])
        item.setdefault("amenities", [])
        return item


persu_client = PersuAPIClient()