# api.py
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
import os
from typing import Any, Optional
import uuid

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from llm_client import LLMServiceError, llm_client
from bot import handle_chat_turn
from config import Settings, get_settings
from persu_client import PersuBackendError, UpstreamAuthError, persu_client
from session_store import session_store

settings = get_settings()

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("persu_chatbot.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Manage startup validation, pooled HTTP client lifecycle, and Redis cleanup."""
    current_settings = get_settings()
    if current_settings.is_production and not current_settings.redis_url.strip():
        raise RuntimeError("REDIS_URL must be configured when APP_ENV=production.")
    await persu_client.startup()
    await llm_client.startup()
    try:
        yield
    finally:
        await llm_client.shutdown()
        await persu_client.shutdown()
        await session_store.close()


router = APIRouter()


# ---------------------------------------------------------------------------
# Consistent Error Envelope (matches persu-backend: {"error": {"code", "message"}})
# ---------------------------------------------------------------------------

def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


async def upstream_auth_exception_handler(_: Request, exc: UpstreamAuthError) -> JSONResponse:
    logger.info("Upstream authentication failed: %s", exc)
    return _error_response(
        status.HTTP_401_UNAUTHORIZED,
        "unauthorized",
        "Authentication credentials are invalid or expired.",
    )


async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    logger.info("Validation error: %s", errors)
    is_session_id_error = any("session_id" in (err.get("loc") or ()) for err in errors)
    status_code = (
        status.HTTP_422_UNPROCESSABLE_CONTENT
        if is_session_id_error
        else status.HTTP_400_BAD_REQUEST
    )
    return _error_response(
        status_code,
        "validation_error",
        "درخواست ارسالی نامعتبر است. لطفاً session_id (UUID معتبر) و متن پیام (حداکثر ۱۵۰۰ کاراکتر) را بررسی کنید.",
    )


async def llm_exception_handler(_: Request, exc: LLMServiceError) -> JSONResponse:
    st = exc.llm_status
    http_code = (
        status.HTTP_429_TOO_MANY_REQUESTS
        if st.status in {"quota_exhausted", "rate_limited"}
        else status.HTTP_503_SERVICE_UNAVAILABLE
    )
    return _error_response(
        http_code,
        st.error_code or "llm_error",
        st.error_message or "خطا در ارتباط با سرویس هوش مصنوعی.",
    )


async def http_exception_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    code_map = {
        400: "validation_error",
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
        405: "method_not_allowed",
        429: "rate_limited",
        503: "upstream_unavailable",
    }
    code = code_map.get(exc.status_code, "http_error")
    message = exc.detail if isinstance(exc.detail, str) else "خطا در پردازش درخواست."
    return _error_response(exc.status_code, code, message)


async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled chatbot error: %s", exc)
    return _error_response(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "internal_error",
        "خطای داخلی در سرویس چت‌بات رخ داد. لطفاً دوباره تلاش کنید.",
    )


# ---------------------------------------------------------------------------
# Caller Identity Dependency (Auth & Session Isolation)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CallerIdentity:
    user_id: Optional[str]
    device_id: Optional[str]
    authorization: Optional[str]
    user_profile: Optional[dict[str, Any]] = None


async def resolve_caller_identity(
    authorization: Optional[str] = Header(default=None),
    x_device_id: Optional[str] = Header(default=None),
) -> CallerIdentity:
    clean_device_id = x_device_id.strip() if x_device_id and x_device_id.strip() else None
    if authorization is None:
        return CallerIdentity(user_id=None, device_id=clean_device_id, authorization=None)

    try:
        user = await persu_client.get_user_profile(authorization)
    except PersuBackendError as exc:
        logger.warning("Upstream /api/me unavailable during identity check: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="سرویس احراز هویت موقتاً در دسترس نیست. لطفاً چند لحظه دیگر تلاش کنید.",
        ) from exc

    user_id = str((user or {}).get("id") or "").strip()
    if not user_id:
        raise UpstreamAuthError("Authentication credentials are invalid or expired.")

    return CallerIdentity(
        user_id=user_id,
        device_id=clean_device_id,
        authorization=authorization,
        user_profile=user,
    )


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    session_id: uuid.UUID = Field(
        ...,
        description="شناسه یکتای نشست گفتگو (UUID الزامی تولیدشده در فرانت‌اند)",
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=1500,
        description="متن پیام کاربر",
    )


class ChatDataResponse(BaseModel):
    reply: str
    intent: str
    match_type: str
    extracted_filters: dict[str, Any]
    facilities: list[dict[str, Any]]
    booking_status: str
    action: Optional[dict[str, Any]] = None
    invoice: Optional[dict[str, Any]] = None
    quick_replies: list[str]
    llm_status: Optional[dict[str, Any]] = None


class ChatResponse(BaseModel):
    status: str = "success"
    session_id: str
    data: ChatDataResponse


# ---------------------------------------------------------------------------
# Operational & Chat Endpoints
# ---------------------------------------------------------------------------

@router.get("/healthz", tags=["System"])
async def healthz() -> dict[str, str]:
    """Fast liveness probe for Docker / Ansible / Load Balancer."""
    return {"status": "ok"}


@router.get("/readyz", tags=["System"])
async def readyz(check_llm: bool = False) -> Any:
    """Readiness diagnostic endpoint checking Persu backend, Redis, and Cloudflare LLM."""
    current_settings = get_settings()
    backend_ok = await persu_client.health_check()
    store_mode = await session_store.ping()
    llm_state = (
        (await llm_client.health_check()).to_dict()
        if check_llm
        else llm_client.last_status.to_dict()
    )

    redis_ok = (
        store_mode == "redis"
        if (current_settings.is_production or session_store._redis is not None)
        else store_mode == "memory"
    )
    is_healthy = backend_ok and redis_ok
    payload = {
        "status": "ok" if is_healthy else "degraded",
        "backend_connected": backend_ok,
        "backend_url": current_settings.backend_base_url,
        "session_store": store_mode,
        "llm_provider": current_settings.llm_provider,
        "llm_configured": current_settings.is_llm_configured,
        "llm_status": llm_state,
    }
    if not is_healthy:
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload)
    return payload


@router.get("/", include_in_schema=False)
async def root(request: Request) -> Any:
    """Serve local test UI only in debug mode; return service metadata in production."""
    if get_settings().debug:
        ui_path = os.path.join(os.path.dirname(__file__), "index.html")
        if os.path.exists(ui_path):
            return FileResponse(ui_path)
    payload: dict[str, Any] = {
        "service": "persu-chatbot",
        "version": request.app.version,
        "health": "/healthz",
    }
    if request.app.docs_url:
        payload["docs"] = request.app.docs_url
    return payload


@router.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
async def chat_endpoint(
    req: ChatRequest,
    identity: CallerIdentity = Depends(resolve_caller_identity),
) -> dict[str, Any]:
    clean_message = req.message.strip()
    clean_session_id = str(req.session_id)

    if not clean_message:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="متن پیام نمی‌تواند خالی باشد.",
        )

    session = await session_store.get(clean_session_id, user_id=identity.user_id)
    if identity.user_id is None:
        if session.device_id and session.device_id != identity.device_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="دسترسی به این نشست برای دستگاه دیگری ثبت شده است.",
            )
        if identity.device_id and not session.device_id:
            session.device_id = identity.device_id

    result = await handle_chat_turn(
        clean_message,
        session,
        authorization_header=identity.authorization,
        user_profile=identity.user_profile,
    )
    await session_store.save(clean_session_id, session, user_id=identity.user_id)

    return {
        "status": "success",
        "session_id": clean_session_id,
        "data": result,
    }


@router.get("/api/chat/sessions", tags=["Chat"])
async def list_sessions_endpoint(
    limit: int = 20,
    identity: CallerIdentity = Depends(resolve_caller_identity),
) -> dict[str, Any]:
    """List saved conversation sessions for the authenticated user or guest device."""
    safe_limit = min(30, max(1, limit))
    sessions = await session_store.list_sessions(
        user_id=identity.user_id,
        device_id=identity.device_id,
        limit=safe_limit,
    )
    return {"status": "success", "sessions": sessions}


@router.get("/api/chat/sessions/{session_id}", tags=["Chat"])
async def get_session_endpoint(
    session_id: uuid.UUID,
    identity: CallerIdentity = Depends(resolve_caller_identity),
) -> dict[str, Any]:
    """Retrieve stored messages and context for a previously saved conversation."""
    clean_id = str(session_id)
    existing = await session_store.get_existing(clean_id, user_id=identity.user_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="گفت‌وگوی مورد نظر یافت نشد یا منقضی شده است.",
        )
    if identity.user_id is None:
        if not identity.device_id or (existing.device_id and existing.device_id != identity.device_id):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="شما مجاز به مشاهده این گفت‌وگو نیستید.",
            )
    return {
        "status": "success",
        "session_id": clean_id,
        "data": {
            "title": existing.title,
            "updated_at": existing.updated_at,
            "messages": existing.messages,
            "facilities": existing.last_facilities,
        },
    }


@router.delete(
    "/api/chat/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Chat"],
)
async def clear_session_endpoint(
    session_id: uuid.UUID,
    identity: CallerIdentity = Depends(resolve_caller_identity),
) -> Response:
    """Clear conversation history and context for the caller's own scoped session."""
    clean_id = str(session_id)
    if identity.user_id is None:
        if not identity.device_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication or device identification is required to delete a session.",
            )
        existing = await session_store.get(clean_id, user_id=None)
        if (existing.device_id and existing.device_id != identity.device_id) or (
            not existing.device_id and existing.messages
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="شما مجاز به حذف این نشست نیستید.",
            )

    await session_store.clear(clean_id, user_id=identity.user_id, device_id=identity.device_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)

def create_app(settings_override: Optional[Settings] = None) -> FastAPI:
    """Build and configure the FastAPI application from runtime settings."""
    resolved = settings_override or get_settings()
    disable_docs = resolved.is_production

    fastapi_app = FastAPI(
        title="Persu AI Assistant API (ARENA)",
        description="میکروسرویس چت‌بات هوشمند سامانه ورزشی پرسو (متصل به API واقعی Persu و Redis)",
        version="3.0.0",
        lifespan=lifespan,
        docs_url=None if disable_docs else "/docs",
        redoc_url=None if disable_docs else "/redoc",
        openapi_url=None if disable_docs else "/openapi.json",
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=resolved.cors_headers_list,
    )

    fastapi_app.add_exception_handler(UpstreamAuthError, upstream_auth_exception_handler)
    fastapi_app.add_exception_handler(RequestValidationError, validation_exception_handler)
    fastapi_app.add_exception_handler(LLMServiceError, llm_exception_handler)
    fastapi_app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    fastapi_app.add_exception_handler(Exception, unhandled_exception_handler)
    fastapi_app.include_router(router)
    return fastapi_app


app = create_app()
