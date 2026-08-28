"""Typed, environment-backed application configuration."""

from functools import lru_cache
from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration loaded from ``AAMA_`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="AAMA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "adaptive-ai-memory-agent"
    environment: str = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000
    qdrant_url: AnyHttpUrl = "http://localhost:6333"
    qdrant_collection: str = "adaptive_memories_v1"
    qdrant_timeout_seconds: float = 5.0
    embedding_provider: Literal["fastembed"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimensions: int = 384
    embedding_cache_path: str = "/opt/fastembed-cache"
    llm_api_key: SecretStr | None = None
    llm_model: str = "gpt-5-mini"
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    llm_max_output_tokens: int = Field(default=512, ge=1, le=16_384)
    chat_default_top_k: int = Field(default=5, ge=1, le=20)
    chat_default_score_threshold: float = Field(default=0.65, ge=-1.0, le=1.0)
    chat_context_max_chars: int = Field(default=8000, ge=256, le=100_000)
    chat_message_max_chars: int = Field(default=4000, ge=1, le=100_000)
    memory_auto_write: bool = True
    memory_match_threshold: float = Field(default=0.70, ge=-1.0, le=1.0)
    memory_match_top_k: int = Field(default=3, ge=1, le=10)
    memory_intelligence_model: str = "gpt-5-mini"
    memory_max_candidates: int = Field(default=5, ge=1, le=10)
    memory_intelligence_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    memory_intelligence_max_output_tokens: int = Field(default=768, ge=1, le=16_384)


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""

    return Settings()
