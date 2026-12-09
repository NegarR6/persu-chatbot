# config.py
from __future__ import annotations

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    debug: bool = False

    google_api_key: str = ""

    persu_backend_url: str = "https://api.persu.fpna.ir"
    persu_http_timeout: float = 10.0

    redis_url: str = ""
    session_ttl_seconds: int = 86400

    cors_allowed_origins: str = (
        "http://localhost:3000,http://127.0.0.1:3000,https://persu.fpna.ir"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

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


@lru_cache
def get_settings() -> Settings:
    return Settings()