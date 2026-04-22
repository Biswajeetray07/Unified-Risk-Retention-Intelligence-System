# ============================================================================
# URRIS v3.5 — Configuration Loader
# Centralized settings management using pydantic-settings
# ============================================================================

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Database ───────────────────────────────────────────────────────────
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "urris"
    postgres_user: str = "urris_admin"
    postgres_password: str = "urris_secret_2024"
    database_url: str = "postgresql://urris_admin:urris_secret_2024@localhost:5432/urris"

    # ── MLflow ─────────────────────────────────────────────────────────────
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "urris-experiments"

    # ── FastAPI ────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_debug: bool = True

    # ── Application ────────────────────────────────────────────────────────
    log_level: str = "DEBUG"
    environment: str = "development"


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings (singleton)."""
    return Settings()
