# config.py
from __future__ import annotations

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    debug: bool = False

    google_api_key: str = ""

    persu_backend_url: str = "https://api.persu.fpna.ir"
    persu_http_timeout: float = 5.0
    persu_me_timeout: float = 3.0
    persu_facilities_timeout: float = 4.0

    chat_request_budget_seconds: float = 24.0
    gemini_models: str = "gemini-2.5-flash,gemini-2.0-flash"
    llm_max_attempts: int = 2
    llm_per_attempt_timeout: float = 8.0

    redis_url: str = ""
    session_ttl_seconds: int = 86400

    cors_allowed_origins: str = (
        "http://localhost:3000,http://127.0.0.1:3000,https://persu.fpna.ir"
    )
    cors_allowed_headers: str = (
        "Authorization,Content-Type,Accept,X-App-Version,"
        "x-platform,X-Client-Locale,x-seconds-from-utc,x-device-id,x-device-info"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() == "production"

    @property
    def backend_base_url(self) -> str:
        return self.persu_backend_url.rstrip("/")

    @property
    def cors_origins_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.cors_allowed_origins.split(",")
            if origin.strip()
        ]

    @property
    def cors_headers_list(self) -> list[str]:
        return [
            header.strip()
            for header in self.cors_allowed_headers.split(",")
            if header.strip()
        ]

    @property
    def gemini_models_list(self) -> list[str]:
        return [
            model.strip()
            for model in self.gemini_models.split(",")
            if model.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()