<div align="center">

#  Persu AI Assistant
**Production-grade conversational AI microservice for the Persu sports facility discovery & booking platform.**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.166-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Cloudflare Workers AI](https://img.shields.io/badge/Cloudflare-Workers%20AI-F38020?style=for-the-badge&logo=cloudflare&logoColor=white)](https://developers.cloudflare.com/workers-ai/)
[![Redis](https://img.shields.io/badge/Redis-Session%20Store-DC382D?style=for-the-badge&logo=redis&logoColor=white)](https://redis.io/)
[![Docker GHCR](https://img.shields.io/badge/GHCR-Container%20Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://github.com/NegarR6/persu-chatbot/pkgs/container/persu-chatbot)
[![Tests](https://img.shields.io/badge/Pytest-41%20Passing-2EA44F?style=for-the-badge&logo=pytest&logoColor=white)](#testing)

*Hybrid Neuro-Symbolic Architecture • Zero-Fabrication Policy • Jalali Calendar & Live Reservations • IDOR-Safe Multi-Worker Sessions*

</div>

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Key Capabilities](#key-capabilities)
- [Project Structure](#project-structure)
- [API Reference](#api-reference)
- [Configuration & Environment Variables](#configuration--environment-variables)
- [Local Development](#local-development)
- [Testing](#testing)
- [Docker & Production Deployment](#docker--production-deployment)
- [Frontend & Backend Integration Notes](#frontend--backend-integration-notes)

---

## Overview

**Persu AI Assistant (`ARENA`)** is an independent, async FastAPI microservice built to power natural Persian conversational discovery, real-time slot availability, reservations, cost splitting, and policy Q&A for the **Persu** platform.

Unlike fragile prompt-only wrappers, `ARENA` uses a **Hybrid Neuro-Symbolic** pipeline:
1. **Deterministic Fast-Path (0 LLM Neurons):** Handles guardrails, Persian/Arabic normalization, implicit budget math, split-cost calculations, comparisons, Jalali date/time extraction, slot availability, reservations, cancellations, and policy RAG deterministically with sub-millisecond overhead.
2. **Cloudflare Workers AI Fallback:** Ambiguous or open-ended queries route to Cloudflare Workers AI's OpenAI-compatible Chat Completions API (accessible directly from Iran-hosted servers) with model rotation (`llama-3.3-70b-instruct-fp8-fast` → `llama-3.1-8b-instruct`) and strict per-request latency budgets.
3. **Resilient Local Fallback & Transparent Diagnostics:** If Cloudflare's daily free neuron allocation (`429/4006`) is exhausted or unreachable, the engine degrades gracefully while surfacing structured error telemetry in `data.llm_status` and `/readyz?check_llm=true`.

---

## Architecture

```mermaid
flowchart LR
    Client["Next.js Frontend / Client<br/>(UUID session_id + JWT or x-device-id)"] --> API["FastAPI Gateway<br/>(api.py)"]

    subgraph Microservice ["persu-chatbot Microservice"]
        API --> Auth["CallerIdentity<br/>(401 vs 503 Guard)"]
        API --> Redis[("Redis Session Store<br/>user:{uid}:{sid}<br/>guest:{sid}")]
        API --> Engine["Hybrid Orchestrator<br/>(bot.py | 24s Budget)"]

        Engine --> Guard["Layer 1: Guardrails<br/>(Injection & Profanity)"]
        Guard --> FastPath["Layer 2: Fast-Path NLP<br/>(0 Neurons • Jalali • Math)"]
        FastPath -- "Ambiguous Query" --> LLM["CloudflareLLMClient<br/>(Pooled httpx • 429/4006 Aware)"]
        FastPath -- "Deterministic Intent" --> Port["PersuClient & BookingPort<br/>(Pooled httpx • Zero-Fabrication)"]
        LLM --> Port
    end

    Auth -- "GET /api/me" --> Backend["persu-backend (Django REST)"]
    Port -- "GET /api/facilities (DRF Paginated)<br/>GET /api/facilities/{id}<br/>GET .../availability<br/>POST/GET /api/reservations<br/>POST /api/payments/*" --> Backend
    LLM -- "POST /ai/v1/chat/completions" --> CF["Cloudflare Workers AI"]
```

---

## Key Capabilities

### Hybrid AI & Persian NLP
- **Iran-Server Compatible LLM:** Powered by **Cloudflare Workers AI** via a lightweight, pooled `httpx.AsyncClient` with zero heavy LangChain/Gemini runtime dependencies.
- **Neuron-Saving Fast-Path:** Roughly 70–80% of common sports queries execute deterministically at **0 neuron cost**, preserving Cloudflare's 10,000 daily free neurons.
- **Quota & Error Visibility:** Explicitly differentiates `llm_quota_exhausted` (`429/4006`), `llm_rate_limited` (`429`), `llm_auth_error` (`401/403`), `llm_timeout`, and `llm_unconfigured`. Supports both graceful fallback with inline diagnostics (`LLM_SHOW_ERROR_IN_REPLY`) and fail-fast HTTP `429`/`503` mode (`LLM_STRICT_ERROR=true`).
- **Rich Persian Reasoning:** Implicit budget math (*"ما ۵ نفریم نفری ۸۰ تومن داریم"* → `max_price: 400,000`), per-player cost splitting (*دونگ*), $O(1)$ ordinal/attribute coreference (*"اولی"*, *"ارزون‌تره"*), two-venue named comparison, conditional availability branching (*"اگه X پره، وگرنه Y"*), and unsupported-sport detection.
- **Multi-Session History & Guided Clarification:** Indexes up to 30 recent conversations per user/device in Redis (`GET /api/chat/sessions`), asks targeted slot-filling questions for underspecified queries (e.g., bare `"استخر"`), and expands Tehran regional queries (*غرب/شرق/شمال/جنوب تهران*) into neighborhood matches.


### Live `persu-backend` Integration (Pagination, Availability & Reservations)
- **DRF Pagination Contract:** Consumes `GET /api/facilities` with `q`, `city`, `type`, `page`, and `page_size` (capped at `100`) under the `{count, next, previous, results}` envelope, while maintaining zero-downtime backward compatibility with legacy `{facilities}` payloads.
- **Facility Detail & Zero-Fabrication:** Enriches missing metadata via `GET /api/facilities/{id}` with a 5-minute TTL cache. Absent backend fields remain `None`/`null`—the assistant never fabricates `availability=True`, `0` Toman, or `0` ratings.
- **Real-Time Jalali Availability:** Converts relative and explicit Persian dates (*امروز، فردا، پنج‌شنبه، ۱۴۰۵/۰۹/۲۵*) in `Asia/Tehran` timezone without external dependencies (`jalali_utils.py`) and queries `GET /api/facilities/{id}/availability`.
- **End-to-End Booking & Payment Flow:**
  - Creates server-priced `pending_payment` reservations via `POST /api/reservations` (never submits client prices; clearly communicates the 15-minute payment hold and server-side confirmation rule).
  - Surfaces structured `data.invoice` and `data.action` (`type: "open_payment"`) for frontend payment redirects.
  - Supports `GET /api/reservations` (list user bookings), `POST /api/reservations/{id}/cancel` (pre-start cancellation with transparent mock-gateway no-auto-refund notice), `POST /api/payments/initiate` (idempotent resume), and `POST /api/payments/{id}/verify`.

### Production Security & Reliability
- **IDOR-Proof Session Isolation:** Enforces mandatory UUID `session_id` (`HTTP 422` on missing/invalid UUID). Authenticated sessions are namespaced under `chat:session:user:{user_id}:{session_id}` via `/api/me`; guest sessions are bound to `x-device-id` (`403` on device mismatch, `401` on anonymous delete).
- **Clean Auth vs. Outage Semantics:** Expired/malformed Bearer tokens return `HTTP 401` (`code: "unauthorized"`) to trigger frontend token refresh; `/api/me` timeouts or `5xx` return `HTTP 503` (`code: "upstream_unavailable"`) so users are never logged out by transient backend hiccups.
- **Strict Latency Budget & Pooled I/O:** Enforces an end-to-end `CHAT_REQUEST_BUDGET_SECONDS=24.0` deadline via `asyncio.timeout`, shared connection pools managed in FastAPI `lifespan`, and mandatory `REDIS_URL` validation when `APP_ENV=production`.
- **Guardrails & Privacy:** Blocks prompt-injection/price-tampering attempts and profanity prior to LLM execution; never persists raw JWTs in Redis.

---

## Project Structure

| File / Directory | Responsibility |
| :--- | :--- |
| `api.py` | FastAPI app, `lifespan` pool/Redis management, CORS, `CallerIdentity` auth/device isolation, unified Persu error envelope, `/healthz`, `/readyz`, `/api/chat`, and session delete endpoints. |
| `bot.py` | Core async orchestrator: guardrails, hybrid intent extraction, paginated search, availability lookup, reservation/payment lifecycle, comparison, split-cost math, and dynamic quick replies. |
| `persu_client.py` | Pooled `httpx.AsyncClient` for `persu-backend` (paginated facilities, detail TTL cache, availability, reservations, payments, `/api/me`) and `NormalizedFacility` zero-fabrication schema. |
| `booking_port.py` | Decoupled `BookingPort` abstraction with `PersuReservationBookingPort` (live booking & open-slot hints) and `RedirectBookingPort` fallback. |
| `llm_client.py` | Async Cloudflare Workers AI client (OpenAI-compatible endpoint), model rotation, `429/4006` quota classification, event-loop-safe pooling, and live health probe. |
| `jalali_utils.py` | Dependency-free Jalali ↔ Gregorian calendar conversion (`Asia/Tehran`), Persian weekday/relative date resolver, `HH:MM` time parser, and session-count extractor. |
| `advanced_intents.py` | Conditional availability parsing, direct two-venue named comparison extraction, unsupported sport detection, meta-complaint handling, and JWT-fingerprint nickname caching. |
| `session_store.py` | Multi-worker Redis session store with user/guest key namespacing, sliding window bounds (last 6 turns / 5 facilities), and dev-only in-memory fallback. |
| `policies.py` | Persian/Arabic text normalization, 20+ canonical Persu sport mappings, city lists, `SYSTEM_TRUTHFULNESS_POLICY`, and platform RAG policy documents. |
| `config.py` | Strongly typed `pydantic-settings` configuration with production safety checks. |
| `tests/` | 41 automated `pytest` tests covering API contracts, IDOR isolation, DRF pagination, reservations/payments, Cloudflare quota handling, guardrails, and latency budgets. |

---

## API Reference

All endpoints return the standard Persu error envelope on failure:

```json
{
  "error": {
    "code": "validation_error",
    "message": "Human-readable error description."
  }
}
```

### Endpoints Summary

| Method | Path | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/healthz` | None | Fast liveness probe (`{"status": "ok"}`). |
| `GET` | `/readyz` | None | Readiness probe checking Persu backend, Redis, and last LLM state. Returns `503` if degraded. Pass `?check_llm=true` to run a live Cloudflare Workers AI ping. |
| `POST` | `/api/chat` | Optional Bearer or `x-device-id` | Main conversational endpoint. Requires a valid UUID `session_id`. |
| `GET` | `/api/chat/sessions` | Bearer or `x-device-id` | Lists saved conversation summaries (newest first) owned by the authenticated user or guest device. |
| `GET` | `/api/chat/sessions/{session_id}` | Bearer or `x-device-id` | Retrieves stored messages and facility context for a saved conversation (`403` on IDOR mismatch). |
| `DELETE` | `/api/chat/sessions/{session_id}` | Bearer or `x-device-id` | Clears the caller's own scoped session history and index entry (`204 No Content`). |


### `POST /api/chat` Request

```bash
curl -X POST [http://127.0.0.1:8001/api/chat](http://127.0.0.1:8001/api/chat) \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <access_token>" \
  -d '{
    "session_id": "550e8400-e29b-41d4-a716-446655440000",
    "message": "رزرو زمین فوتبال نمونه تاریخ ۱۴۰۵-۰۹-۲۵ ساعت ۱۸ برای ۲ سانس ۶ نفر"
  }'
```

*(For guest users, omit `Authorization` and include `-H "x-device-id: <client-device-id>"`.)*

### `POST /api/chat` Response

```json
{
  "status": "success",
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "data": {
    "reply": "🧾 **پیش‌رزرو مجموعه زمین فوتبال نمونه ثبت شد (در انتظار پرداخت):** ...",
    "intent": "book",
    "match_type": "exact",
    "extracted_filters": { "...": "..." },
    "facilities": [
      {
        "id": "0d92ff6c-71c4-5b18-be83-d42db126cfe8",
        "name": "زمین فوتبال نمونه",
        "type": "فوتبال",
        "location": "تهران",
        "price": 150000.0,
        "rating": 4.7,
        "availability": true,
        "hours": "08:00 - 23:00",
        "gender": null,
        "phone": null,
        "amenities": null,
        "picture": null
      }
    ],
    "booking_status": "pending_payment",
    "action": {
      "type": "open_payment",
      "url": "[https://persu.fpna.ir/payment?authority=mock-](https://persu.fpna.ir/payment?authority=mock-)...",
      "reservation_id": "8d9a5b2e-6e8b-4f7a-9c3e-2b1a8f0d4c11",
      "payment_id": "9f1a5b2e-6e8b-4f7a-9c3e-2b1a8f0d4c22",
      "facility_id": "0d92ff6c-71c4-5b18-be83-d42db126cfe8",
      "facility_name": "زمین فوتبال نمونه"
    },
    "invoice": {
      "reservation_id": "8d9a5b2e-6e8b-4f7a-9c3e-2b1a8f0d4c11",
      "status": "pending_payment",
      "date": "1405-09-25",
      "start_time": "18:00",
      "end_time": "20:00",
      "sessions": 2,
      "players": 6,
      "price_per_session": 150000.0,
      "total_price": 300000.0,
      "payment_id": "9f1a5b2e-6e8b-4f7a-9c3e-2b1a8f0d4c22",
      "authority": "mock-...",
      "payment_status": "initiated",
      "payment_url": "[https://persu.fpna.ir/payment?authority=mock-](https://persu.fpna.ir/payment?authority=mock-)...",
      "hold_ttl_minutes": 15
    },
    "quick_replies": [
      "وضعیت پرداختم چطور شد؟",
      "لینک پرداختم رو بده",
      "لغو این رزرو",
      "لیست رزروهای من"
    ],
    "llm_status": {
      "provider": "cloudflare",
      "model": "",
      "status": "fast_path",
      "error_code": null,
      "error_message": null,
      "http_status": null
    }
  }
}
```

### Action Types & HTTP Status Codes

| `data.action.type` | Payload Fields | Frontend Behavior |
| :--- | :--- | :--- |
| `open_facility` | `path: "/facilities/{id}"`, `facility_id`, `facility_name`, `requested_slot` | Navigate user to the facility detail/booking page. |
| `open_payment` | `url`, `reservation_id`, `payment_id`, `facility_id` | Redirect user to the payment page (`paymentUrl`). |
| `open_profile` | `path: "/profile"` | Navigate user to their reservations/profile dashboard. |

| HTTP Status | Error Code | Trigger |
| :--- | :--- | :--- |
| `400` | `validation_error` | Blank message or message exceeding 1,500 characters. |
| `401` | `unauthorized` | Expired/invalid/malformed Bearer token, or anonymous `DELETE` without `x-device-id`. |
| `403` | `forbidden` | Guest session accessed or deleted from a different `x-device-id`. |
| `422` | `validation_error` | Missing or non-UUID `session_id`. |
| `429` | `llm_quota_exhausted` / `llm_rate_limited` | Cloudflare quota/rate limit reached when `LLM_STRICT_ERROR=true`. |
| `503` | `upstream_unavailable` / `llm_*` | `/api/me` outage, degraded `/readyz`, or strict LLM connectivity failure. |

---

## Configuration & Environment Variables

Copy `.env.example` to `.env` for local development. **Never commit `.env` or real tokens.**

| Variable | Default | Required in Prod | Description |
| :--- | :--- | :---: | :--- |
| `APP_ENV` | `development` | Yes (`production`) | Enables strict Redis validation and production hardening when set to `production`. |
| `DEBUG` | `false` | No (`false`) | Enables debug logging and local `index.html` test UI at `/`. |
| `LLM_PROVIDER` | `cloudflare` | No | Active LLM provider identifier. |
| `CLOUDFLARE_ACCOUNT_ID` | `""` | Yes | 32-character Cloudflare Account ID (from **AI → Workers AI → Use REST API**). |
| `CLOUDFLARE_API_TOKEN` | `""` | Yes | Cloudflare API Token with `Account → Workers AI (Read/Edit)` permissions. |
| `CLOUDFLARE_MODELS` | `@cf/meta/llama-3.3-70b-instruct-fp8-fast,@cf/meta/llama-3.1-8b-instruct` | No | Comma-separated model rotation order. |
| `LLM_TIMEOUT_SECONDS` | `12.0` | No | Per-attempt timeout for Cloudflare Workers AI calls. |
| `LLM_MAX_ATTEMPTS` | `2` | No | Maximum models tried per chat turn. |
| `LLM_STRICT_ERROR` | `false` | No | If `true`, returns HTTP `429`/`503` on LLM error instead of falling back locally. |
| `LLM_SHOW_ERROR_IN_REPLY` | `true` (dev) | No | Appends a clear error code banner to replies when LLM fails (useful for staging diagnostics). |
| `PERSU_BACKEND_URL` | `https://api.persu.fpna.ir` | Yes | Base URL of `persu-backend` (no trailing slash). |
| `PERSU_HTTP_TIMEOUT` | `12.0` | No | Default HTTP client timeout for backend requests. |
| `PERSU_ME_TIMEOUT` | `4.0` | No | Dedicated timeout for `GET /api/me` identity checks. |
| `PERSU_FACILITIES_TIMEOUT` | `10.0` | No | Dedicated timeout for facilities, availability, and reservation endpoints. |
| `CHAT_REQUEST_BUDGET_SECONDS` | `24.0` | No | Hard end-to-end latency deadline for a single chat turn. |
| `REDIS_URL` | `""` | **Yes** | Redis connection string (e.g. `redis://redis:6379/2`). Mandatory when `APP_ENV=production`. |
| `SESSION_TTL_SECONDS` | `86400` | No | Session expiration TTL in seconds (default 24 hours). |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000,https://persu.fpna.ir` | Yes | Comma-separated allowed browser origins. |
| `CORS_ALLOWED_HEADERS` | `Authorization,Content-Type,Accept,X-App-Version,x-platform,X-Client-Locale,x-seconds-from-utc,x-device-id,x-device-info` | No | Comma-separated allowed CORS headers. |

---

## Local Development

```bash
# 1. Create and activate virtual environment
python -m venv venv

# Windows PowerShell
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

# 2. Install runtime + test dependencies
pip install -r requirements-dev.txt

# 3. Configure environment
cp .env.example .env
# Fill in CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in .env

# 4. Run development server
uvicorn api:app --host 127.0.0.1 --port 8001 --reload
```

Verify live connectivity to both `persu-backend` and Cloudflare Workers AI:
- Swagger UI: `http://127.0.0.1:8001/docs`
- Live Readiness Check: `http://127.0.0.1:8001/readyz?check_llm=true`

---

## Testing

The test suite includes **41 automated unit and integration tests** fully isolated from local `.env` secrets via `tests/conftest.py` (no external network calls or Cloudflare neurons consumed during `pytest`).

```bash
pytest -v
```

| Test Module | Coverage |
| :--- | :--- |
| `tests/test_api.py` | `/healthz`, `/readyz` (`503` on degraded backend/Redis), production Redis enforcement, mandatory UUID `session_id`, user/guest IDOR isolation, `401` vs `503` auth semantics, CORS preflight (`x-device-id`), error envelope. |
| `tests/test_reservations_integration.py` | Jalali date/time/session parsing, live `/availability` open slots & quick replies, `POST /api/reservations` (server-only pricing), `409 slot_unavailable` recovery, `/payments/initiate` (empty URL when paid), `/payments/{id}/verify`, `/cancel`, and `401` propagation. |
| `tests/test_bot_engine.py` | Prompt-injection/profanity guardrails, implicit budget math, DRF pagination & `GET /api/facilities/{id}`, Zero-Fabrication (`None` preservation), and strict latency budget enforcement. |
| `tests/test_llm_client.py` | Cloudflare JSON extraction, `429/4006` daily neuron exhaustion banners, and `LLM_STRICT_ERROR=true` (`HTTP 429`). |
| `tests/test_advanced_intents.py` | Conditional availability branching, two-venue named comparisons, multi-intent queries, unsupported sports, and safe nickname caching. |
| `tests/test_policies_and_booking.py` | Persian/Arabic normalization, RAG truthfulness policy, `RedirectBookingPort` & `None` availability handling. |
| `tests/test_session_store.py` | User/guest Redis key namespacing, sliding-window bounds, and production Redis startup guard. |

---

## Docker & Production Deployment

Every push to `main` runs the full `pytest` suite via GitHub Actions (`.github/workflows/publish-ghcr.yml`) and publishes a production container image to GitHub Container Registry:

```text
ghcr.io/negarr6/persu-chatbot:latest
```

### Run via Docker

```bash
docker pull ghcr.io/negarr6/persu-chatbot:latest

docker run -d --name persu-chatbot \
  -p 8000:8000 \
  -e APP_ENV=production \
  -e PORT=8000 \
  -e UVICORN_WORKERS=2 \
  -e REDIS_URL=redis://redis:6379/2 \
  -e PERSU_BACKEND_URL=[https://api.persu.fpna.ir](https://api.persu.fpna.ir) \
  -e CLOUDFLARE_ACCOUNT_ID=your-account-id \
  -e CLOUDFLARE_API_TOKEN=your-api-token \
  -e CORS_ALLOWED_ORIGINS=[https://persu.fpna.ir](https://persu.fpna.ir) \
  ghcr.io/negarr6/persu-chatbot:latest
```

The container runs `exec uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000} --workers${UVICORN_WORKERS:-2}` for clean `SIGTERM` handling and includes a built-in Docker `HEALTHCHECK` against `/healthz`.

---

## Frontend & Backend Integration Notes

- **Nullable Facility Fields:** In `data.facilities[*]`, `price`, `rating`, `availability`, `hours`, `gender`, `phone`, `amenities`, and `picture` may be `null` when absent in the database. UI components must handle `null` gracefully rather than assuming defaults.
- **Payment Confirmation Security:** Creating a reservation via chat always places it in `pending_payment` (15-minute hold) and returns the server-generated `paymentUrl` (Zarinpal StartPay in production, or the signed mock gateway in local/test mode). Only a server-verified payment callback or provider inquiry in `persu-backend` transitions a booking to `confirmed`.
- **Database Bootstrap:** `persu-backend` automatically populates the catalogue (~9,000 scraped facilities) on first startup via `python manage.py import_scraped_facilities --if-empty` (falling back to `seed_facilities --if-empty` if the fixture is absent).