"""Application settings loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_JWT_SECRET = "change-me-in-production-please-use-a-long-random-string"

Environment = Literal["development", "test", "production"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # `WANDB_API_KEY=` in .env means "unset", not ""
        extra="ignore",
        case_sensitive=False,
    )

    # --- Application -----------------------------------------------------------------------
    app_name: str = "AI Research Copilot API"
    app_env: Environment = "development"
    log_level: str = "INFO"
    api_v1_prefix: str = "/api/v1"
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    # --- Database --------------------------------------------------------------------------
    database_url: str = "postgresql+psycopg://research:research@localhost:5432/research_copilot"
    db_echo: bool = False
    db_pool_size: int = 5
    db_max_overflow: int = 10

    # --- Auth ------------------------------------------------------------------------------
    jwt_secret_key: SecretStr = SecretStr(DEFAULT_JWT_SECRET)
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = Field(default=60 * 24, ge=1, le=60 * 24 * 30)

    # --- Integration providers ---------------------------------------------------------------
    # Each value is "mock", "disabled", or a dotted path "package.module:ClassOrFactory".
    # Empty -> "mock" in development/test, "disabled" in production.
    paper_pipeline_provider: str = ""
    retrieval_provider: str = ""
    agent_provider: str = ""
    experiment_provider: str = ""

    agent_timeout_seconds: float = Field(default=120.0, gt=0, le=1800)
    # 75 s: room for the RAG reranker's 60 s budget (RAG_RERANK_TIME_BUDGET_SECONDS) + one pair.
    integration_timeout_seconds: float = Field(default=75.0, gt=0, le=600)
    ingest_timeout_seconds: float = Field(default=300.0, gt=0, le=3600)
    research_history_limit: int = Field(default=20, ge=0, le=200)

    # --- Secrets used by teammates' integrations (never returned or logged) --------------------
    wandb_api_key: SecretStr | None = None
    wandb_entity: str | None = None
    semantic_scholar_api_key: SecretStr | None = None
    llm_api_key: SecretStr | None = None

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.strip()
            if value.startswith("["):
                import json

                return json.loads(value)
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("log_level")
    @classmethod
    def _upper_log_level(cls, value: str) -> str:
        return value.upper()

    @model_validator(mode="after")
    def _check_production_safety(self) -> Settings:
        if self.app_env == "production":
            if self.jwt_secret_key.get_secret_value() == DEFAULT_JWT_SECRET:
                raise ValueError("JWT_SECRET_KEY must be set to a strong secret in production")
            for name in (
                "paper_pipeline_provider",
                "retrieval_provider",
                "agent_provider",
                "experiment_provider",
            ):
                if getattr(self, name).strip().lower() == "mock":
                    raise ValueError(f"{name.upper()}=mock is not allowed when APP_ENV=production")
        return self

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    def provider_spec(self, name: str) -> str:
        """Resolve the configured provider spec for an integration, applying env defaults."""
        raw = getattr(self, f"{name}_provider").strip()
        if raw:
            return raw
        return "disabled" if self.is_production else "mock"


@lru_cache
def get_settings() -> Settings:
    return Settings()
