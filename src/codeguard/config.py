"""Centralized configuration and free-tier provider settings for CodeGuard AI."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["gemini", "openrouter", "groq", "github_models", "ollama"]


class Settings(BaseSettings):
    """Application settings loaded from environment variables or a `.env` file."""

    model_config = SettingsConfigDict(
        env_prefix="CODEGUARD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime & Guardrail defaults (PRD Sections 5.2, 5.3, 5.6, 6, 9)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    fail_open: bool = True
    max_pr_lines_for_inline: int = Field(default=1000, ge=1)
    max_comments_per_pr: int = Field(default=5, ge=1, le=25)
    confidence_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    max_agent_iterations: int = Field(default=8, ge=1, le=20)
    enable_nit_comments: bool = False
    agent_architecture: Literal["multi_agent", "single_agent"] = "multi_agent"

    # Free-tier LLM Router configuration (with role-based routing)
    llm_primary_provider: LLMProvider = "gemini"
    llm_primary_model: str = "gemini/gemini-3.5-flash"
    llm_fallback_provider: LLMProvider = "groq"
    llm_fallback_model: str = "groq/llama-3.3-70b-versatile"
    llm_fast_provider: LLMProvider | None = None
    llm_fast_model: str = "gemini/gemini-3.5-flash-lite"
    llm_critic_provider: LLMProvider | None = None
    llm_critic_model: str | None = None
    llm_timeout_seconds: int = Field(default=45, ge=5, le=180)
    prompt_max_context_chars: int = Field(default=24_000, ge=2000)

    gemini_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    github_models_token: SecretStr | None = None
    ollama_base_url: str = "http://localhost:11434"

    # Qdrant & Local Embedding configuration
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_local_path: str | None = None
    qdrant_code_collection: str = "code_chunks"
    qdrant_docs_collection: str = "doc_chunks"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    retrieval_mode: Literal["hybrid", "dense"] = "hybrid"
    reranker_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-base"

    # Langfuse Observability (Free Hobby Cloud or self-hosted)
    langfuse_enabled: bool = False
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None

    # GitHub & GitLab Integration
    github_token: SecretStr | None = None
    github_api_url: str = "https://api.github.com"
    github_app_id: str | None = None
    github_app_private_key: SecretStr | None = None
    github_webhook_secret: SecretStr | None = None
    gitlab_token: SecretStr | None = None
    gitlab_api_url: str = "https://gitlab.com/api/v4"
    gitlab_webhook_token: SecretStr | None = None

    # Scalable Queue & Quota Guard (Epic 2.5)
    redis_url: str = "redis://localhost:6379/0"
    worker_concurrency: int = Field(default=20, ge=1, le=100)
    repo_daily_token_limit: int = Field(default=200_000, ge=1000)
    repo_monthly_token_limit: int = Field(default=3_000_000, ge=1000)
    repo_daily_request_limit: int = Field(default=100, ge=1)

    @field_validator(
        "gemini_api_key",
        "openrouter_api_key",
        "groq_api_key",
        "github_models_token",
        "qdrant_api_key",
        "langfuse_public_key",
        "langfuse_secret_key",
        "github_token",
        "github_app_private_key",
        "github_webhook_secret",
        "gitlab_token",
        "gitlab_webhook_token",
        mode="before",
    )
    @classmethod
    def _empty_secret_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        if isinstance(value, SecretStr) and not value.get_secret_value().strip():
            return None
        return value

    @field_validator("llm_fast_provider", "llm_critic_provider", mode="before")
    @classmethod
    def _empty_provider_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def _has_provider_credentials(self, provider: LLMProvider) -> bool:
        if provider == "gemini":
            return bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())
        if provider == "openrouter":
            return bool(
                self.openrouter_api_key and self.openrouter_api_key.get_secret_value().strip()
            )
        if provider == "groq":
            return bool(self.groq_api_key and self.groq_api_key.get_secret_value().strip())
        if provider == "github_models":
            tok = self.github_models_token or self.github_token
            return bool(tok and tok.get_secret_value().strip())
        return True  # Ollama uses local HTTP endpoint without API key

    def check_readiness(self) -> list[str]:
        """Return non-fatal configuration warnings for graceful degradation."""
        warnings: list[str] = []

        if not self._has_provider_credentials(self.llm_primary_provider):
            warnings.append(
                f"Primary LLM provider '{self.llm_primary_provider}' has no credentials configured."
            )
        if not self._has_provider_credentials(self.llm_fallback_provider):
            warnings.append(
                f"Fallback LLM provider '{self.llm_fallback_provider}' "
                "has no credentials configured."
            )
        if self.langfuse_enabled and (
            self.langfuse_public_key is None or self.langfuse_secret_key is None
        ):
            warnings.append(
                "Langfuse is enabled but public/secret keys are missing; tracing will be skipped."
            )
        if self.github_token is None:
            warnings.append(
                "GitHub token is not set; PR comment posting is disabled (dry-run only)."
            )

        return warnings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
