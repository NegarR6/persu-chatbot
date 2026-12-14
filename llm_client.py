# llm_client.py
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Optional

import httpx

from config import get_settings

logger = logging.getLogger("persu_chatbot.llm")

CF_OPENAI_URL_TEMPLATE = (
    "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions"
)


@dataclass
class LLMStatus:
    provider: str = "cloudflare"
    model: str = ""
    status: str = "fast_path"  # fast_path | ok | quota_exhausted | rate_limited | auth_error | unconfigured | unreachable | upstream_error | parse_error
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    http_status: Optional[int] = None

    @property
    def is_error(self) -> bool:
        return self.status not in {"fast_path", "ok"}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LLMServiceError(Exception):
    """Raised when LLM fails and LLM_STRICT_ERROR=true."""

    def __init__(self, llm_status: LLMStatus) -> None:
        self.llm_status = llm_status
        super().__init__(llm_status.error_message or llm_status.status)


def _extract_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    """Parse JSON safely even if the LLM wraps it in ```json ... ``` fences."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(0).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _classify_http_error(status_code: int, body_text: str, model: str) -> LLMStatus:
    """Distinguish Cloudflare quota exhaustion (429/4006), rate limit (429/3040), auth (401/403), and 5xx."""
    lower_body = (body_text or "").lower()

    if status_code == 429:
        if any(
            tok in lower_body
            for tok in ("4006", "neuron", "daily free allocation", "quota", "exceeded your", "credit")
        ):
            return LLMStatus(
                provider="cloudflare",
                model=model,
                status="quota_exhausted",
                error_code="llm_quota_exhausted",
                error_message="سهمیه توکن/نورون روزانه Cloudflare Workers AI به پایان رسیده است.",
                http_status=429,
            )
        return LLMStatus(
            provider="cloudflare",
            model=model,
            status="rate_limited",
            error_code="llm_rate_limited",
            error_message="محدودیت تعداد درخواست یا ظرفیت موقت Cloudflare Workers AI تکمیل شده است (HTTP 429).",
            http_status=429,
        )

    if status_code in (401, 403):
        return LLMStatus(
            provider="cloudflare",
            model=model,
            status="auth_error",
            error_code="llm_auth_error",
            error_message="توکن یا Account ID سرویس Cloudflare Workers AI نامعتبر است یا دسترسی Workers AI ندارد (HTTP 401/403).",
            http_status=status_code,
        )

    if status_code == 402:
        return LLMStatus(
            provider="cloudflare",
            model=model,
            status="quota_exhausted",
            error_code="llm_quota_exhausted",
            error_message="اعتبار حساب سرویس هوش مصنوعی به پایان رسیده است (HTTP 402).",
            http_status=402,
        )

    return LLMStatus(
        provider="cloudflare",
        model=model,
        status="upstream_error",
        error_code="llm_upstream_error",
        error_message=f"خطای سرویس Cloudflare Workers AI (HTTP {status_code}).",
        http_status=status_code,
    )


class CloudflareLLMClient:
    """Async client for Cloudflare Workers AI OpenAI-compatible Chat Completions API."""

    def __init__(self) -> None:
        self.last_status: LLMStatus = LLMStatus(status="idle")
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None

    def _build_http_client(self) -> httpx.AsyncClient:
        settings = get_settings()
        return httpx.AsyncClient(
            timeout=httpx.Timeout(
                timeout=settings.llm_timeout_seconds,
                connect=2.0,
                read=settings.llm_timeout_seconds,
                write=3.0,
                pool=2.0,
            ),
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )

    async def startup(self) -> None:
        self._get_client()

    async def shutdown(self) -> None:
        if self._client is not None and not self._client.is_closed:
            try:
                await self._client.aclose()
            except RuntimeError:
                # Ignore when tearing down after the owning event loop has already closed
                pass
        self._client = None
        self._client_loop = None

    def _get_client(self) -> httpx.AsyncClient:
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        loop_changed = (
            self._client_loop is not None
            and running_loop is not None
            and (self._client_loop.is_closed() or self._client_loop is not running_loop)
        )
        if self._client is None or self._client.is_closed or loop_changed:
            self._client = self._build_http_client()
            self._client_loop = running_loop
        return self._client

    async def extract_json_intent(
        self,
        system_prompt: str,
        user_prompt: str,
        deadline: Optional[float] = None,
    ) -> tuple[Optional[dict[str, Any]], LLMStatus]:
        settings = get_settings()

        if not settings.is_llm_configured:
            st = LLMStatus(
                provider="cloudflare",
                status="unconfigured",
                error_code="llm_unconfigured",
                error_message="متغیرهای CLOUDFLARE_ACCOUNT_ID و CLOUDFLARE_API_TOKEN تنظیم نشده‌اند.",
            )
            self.last_status = st
            logger.warning("Cloudflare Workers AI is not configured.")
            return None, st

        url = CF_OPENAI_URL_TEMPLATE.format(account_id=settings.cloudflare_account_id.strip())
        headers = {
            "Authorization": f"Bearer {settings.cloudflare_api_token.strip()}",
            "Content-Type": "application/json",
        }
        models = (settings.cloudflare_models_list or ["@cf/meta/llama-3.1-8b-instruct"])[
            : max(1, settings.llm_max_attempts)
        ]
        last_failure: Optional[LLMStatus] = None

        client = self._get_client()
        for model_name in models:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.4:
                    logger.warning(
                        "Request budget exhausted (%.2fs left); skipping Cloudflare LLM",
                        remaining,
                    )
                    if last_failure is None:
                        last_failure = LLMStatus(
                            provider="cloudflare",
                            model=model_name,
                            status="unreachable",
                            error_code="llm_timeout",
                            error_message="بودجه زمانی پاسخگویی پیش از تماس با Cloudflare Workers AI به پایان رسید.",
                        )
                    break
                attempt_timeout = min(settings.llm_timeout_seconds, max(0.3, remaining - 0.2))
            else:
                attempt_timeout = settings.llm_timeout_seconds

            payload = {
                "model": model_name,
                "temperature": 0,
                "max_tokens": 350,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            try:
                async with asyncio.timeout(attempt_timeout):
                    resp = await client.post(url, headers=headers, json=payload)
            except (httpx.TimeoutException, TimeoutError):
                last_failure = LLMStatus(
                    provider="cloudflare",
                    model=model_name,
                    status="unreachable",
                    error_code="llm_timeout",
                    error_message="پاسخی از Cloudflare Workers AI در زمان مجاز دریافت نشد (Timeout).",
                )
                logger.error("Cloudflare LLM timeout on model=%s", model_name)
                continue
            except httpx.RequestError as exc:
                last_failure = LLMStatus(
                    provider="cloudflare",
                    model=model_name,
                    status="unreachable",
                    error_code="llm_unreachable",
                    error_message=f"خطای اتصال شبکه به Cloudflare Workers AI: {exc.__class__.__name__}",
                )
                logger.error("Cloudflare LLM network error on model=%s: %s", model_name, exc)
                continue

            if resp.status_code != 200:
                last_failure = _classify_http_error(resp.status_code, resp.text[:400], model_name)
                logger.error(
                    "Cloudflare LLM HTTP %s on model=%s: code=%s body=%s",
                    resp.status_code,
                    model_name,
                    last_failure.error_code,
                    resp.text[:250],
                )
                # Quota exhausted or auth error affects the whole account — no need to retry other models
                if last_failure.status in {"quota_exhausted", "auth_error"}:
                    self.last_status = last_failure
                    return None, last_failure
                continue

            try:
                data = resp.json()
                content = (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
            except Exception as exc:
                last_failure = LLMStatus(
                    provider="cloudflare",
                    model=model_name,
                    status="parse_error",
                    error_code="llm_invalid_response",
                    error_message=f"ساختار پاسخ دریافتی از Cloudflare معتبر نبود: {exc.__class__.__name__}",
                    http_status=200,
                )
                logger.warning("Cloudflare response structure error: %s", exc)
                continue

            parsed = _extract_json_object(content)
            if parsed is not None:
                ok_status = LLMStatus(
                    provider="cloudflare",
                    model=model_name,
                    status="ok",
                    http_status=200,
                )
                self.last_status = ok_status
                return parsed, ok_status

            last_failure = LLMStatus(
                provider="cloudflare",
                model=model_name,
                status="parse_error",
                error_code="llm_invalid_json",
                error_message="خروجی مدل Cloudflare فرمت JSON معتبر نداشت.",
                http_status=200,
            )
            logger.warning("Cloudflare returned non-JSON on model=%s: %s", model_name, content[:150])

        final_failure = last_failure or LLMStatus(
            provider="cloudflare",
            status="upstream_error",
            error_code="llm_error",
            error_message="خطای نامشخص در ارتباط با سرویس Cloudflare Workers AI.",
        )
        self.last_status = final_failure
        return None, final_failure

    async def health_check(self) -> LLMStatus:
        """Optional live ping to verify Cloudflare credentials and quota from /readyz?check_llm=true."""
        _, st = await self.extract_json_intent(
            system_prompt='Return ONLY valid JSON: {"ok": true}',
            user_prompt="ping",
        )
        return st


llm_client = CloudflareLLMClient()