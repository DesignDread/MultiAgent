import os

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=(".env", ".env.development.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    query_api_key: str = ""
    database_url: str = ""
    query_rate_limit: int = Field(default=30, ge=1, le=100000)
    fast_model: str = "gemini-2.5-flash-lite"
    reasoning_model: str = "gemini-2.5-flash-lite"
    embedding_model: str = "text-embedding-004"

    # Strict per-agent timeouts (seconds) to bound tail latency
    doc_timeout: float = 3.0
    sql_timeout: float = 5.0
    web_timeout: float = 4.0
    reasoning_timeout: float = 10.0
    fact_check_timeout: float = 5.0

    semantic_cache_threshold: float = 0.90
    cache_ttl_seconds: int = 3600
    cache_max_entries: int = 500
    llm_max_retries: int = 2
    db_path: str = "/tmp/multiagent/enterprise.db" if os.getenv("VERCEL") else "data/enterprise.db"
    docs_dir: str = "/tmp/multiagent/docs" if os.getenv("VERCEL") else "data/docs"
    chunk_size: int = 500
    chunk_overlap: int = 100


settings = Settings()
