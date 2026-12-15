# config.py
from __future__ import annotations

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    debug: bool = False

    # LLM Provider Configuration (Cloudflare Workers AI)
    llm_provider: str = "cloudflare"
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    cloudflare_models: str = "@cf/meta/llama-3.3-70b-instruct-fp8-fast,@cf/meta/llama-3.1-8b-instruct"
    llm_timeout_seconds: float = 12.0
    llm_max_attempts: int = 2
    llm_strict_error: bool = False
    llm_show_error_in_reply: bool = False

    # Persu Backend & Latency Budget
    persu_backend_url: str = "https://api.persu.fpna.ir"
    persu_http_timeout: float = 12.0
    persu_me_timeout: float = 4.0
    persu_facilities_timeout: float = 10.0
    chat_request_budget_seconds: float = 24.0

    # Redis Session Store
    redis_url: str = ""
    session_ttl_seconds: int = 86400

    # CORS
    cors_allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000,https://persu.fpna.ir"
    cors_allowed_headers: str = (
        "Authorization,Content-Type,Accept,X-App-Version,"
        "x-platform,X-Client-Locale,x-seconds-from-utc,x-device-id,x-device-info"
    )

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() == "production"

    @property
    def backend_base_url(self) -> str:
        return self.persu_backend_url.rstrip("/")

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]

    @property
    def cors_headers_list(self) -> list[str]:
        return [h.strip() for h in self.cors_allowed_headers.split(",") if h.strip()]

    @property
    def cloudflare_models_list(self) -> list[str]:
        return [m.strip() for m in self.cloudflare_models.split(",") if m.strip()]

    @property
    def is_llm_configured(self) -> bool:
        acc = self.cloudflare_account_id.strip()
        tok = self.cloudflare_api_token.strip()
        return bool(
            acc
            and tok
            and acc != "your-cloudflare-account-id"
            and tok != "your-cloudflare-api-token"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
