# api.py
from __future__ import annotations

import logging
import os
from typing import Any, Optional

from fastapi import FastAPI, Header, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from bot import handle_chat_turn
from config import get_settings
from persu_client import persu_client
from session_store import session_store

settings = get_settings()

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("persu_chatbot.api")

app = FastAPI(
    title="Persu AI Assistant API (ARENA)",
    description="میکروسرویس چت‌بات هوشمند سامانه ورزشی پرسو (متصل به API واقعی Persu و Redis)",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "Accept",
        "X-App-Version",
        "x-platform",
        "X-Client-Locale",
        "x-seconds-from-utc",
    ],
)


# ---------------------------------------------------------------------------
# Consistent Error Envelope (matches persu-backend: {"error": {"code", "message"}})
# ---------------------------------------------------------------------------

def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    logger.info("Validation error: %s", exc.errors())
    return _error_response(
        status.HTTP_400_BAD_REQUEST,
        "validation_error",
        "درخواست ارسالی نامعتبر است. لطفاً session_id و متن پیام (حداکثر ۱۵۰۰ کاراکتر) را بررسی کنید.",
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    code_map = {
        400: "validation_error",
        401: "unauthorized",
        404: "not_found",
        405: "method_not_allowed",
        429: "rate_limited",
    }
    code = code_map.get(exc.status_code, "http_error")
    message = exc.detail if isinstance(exc.detail, str) else "خطا در پردازش درخواست."
    return _error_response(exc.status_code, code, message)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled chatbot error: %s", exc)
    return _error_response(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "internal_error",
        "خطای داخلی در سرویس چت‌بات رخ داد. لطفاً دوباره تلاش کنید.",
    )


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    session_id: str = Field(
        default="default_user",
        min_length=1,
        max_length=128,
        description="شناسه یکتای نشست گفتگو (تولیدشده در فرانت‌اند، مثلاً UUID)",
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


class ChatResponse(BaseModel):
    status: str = "success"
    session_id: str
    data: ChatDataResponse


# ---------------------------------------------------------------------------
# Operational & Chat Endpoints
# ---------------------------------------------------------------------------

@app.get("/healthz", tags=["System"])
async def healthz() -> dict[str, str]:
    """Fast liveness probe for Docker / Ansible / Load Balancer."""
    return {"status": "ok"}


@app.get("/readyz", tags=["System"])
async def readyz() -> dict[str, Any]:
    """Readiness diagnostic endpoint checking Persu backend and Redis session store."""
    backend_ok = await persu_client.health_check()
    store_mode = await session_store.ping()
    return {
        "status": "ok" if backend_ok else "degraded",
        "backend_connected": backend_ok,
        "backend_url": settings.backend_base_url,
        "session_store": store_mode,
    }


@app.get("/", include_in_schema=False)
async def root() -> Any:
    """Serve local test UI only in debug mode; return service metadata in production."""
    if settings.debug:
        ui_path = os.path.join(os.path.dirname(__file__), "index.html")
        if os.path.exists(ui_path):
            return FileResponse(ui_path)
    return {
        "service": "persu-chatbot",
        "version": app.version,
        "docs": "/docs",
        "health": "/healthz",
    }


@app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
async def chat_endpoint(
    req: ChatRequest,
    authorization: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    clean_message = req.message.strip()
    clean_session_id = req.session_id.strip()

    if not clean_message:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="متن پیام نمی‌تواند خالی باشد.",
        )
    if not clean_session_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="شناسه نشست (session_id) نامعتبر است.",
        )

    session = await session_store.get(clean_session_id)
    result = await handle_chat_turn(
        clean_message,
        session,
        authorization_header=authorization,
    )
    await session_store.save(clean_session_id, session)

    return {
        "status": "success",
        "session_id": clean_session_id,
        "data": result,
    }


@app.delete(
    "/api/chat/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Chat"],
)
async def clear_session_endpoint(session_id: str) -> Response:
    """Clear conversation history and context for a session (for 'New Chat' button)."""
    clean_id = session_id.strip()
    if not clean_id or len(clean_id) > 128:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="شناسه نشست نامعتبر است.",
        )
    await session_store.clear(clean_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)