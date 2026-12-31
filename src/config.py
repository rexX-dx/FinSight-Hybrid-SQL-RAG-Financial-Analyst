"""Centralized application configuration using pydantic-settings."""

from functools import lru_cache
from pathlib import Path
import tempfile
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed runtime configuration loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8-sig",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "FinSight Financial Analyst"
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Google Gemini API (official google-genai SDK)
    gemini_api_key: str = ""
    gemini_router_model: str = "gemini-3.5-flash-lite"
    gemini_sql_model: str = "gemini-3.5-flash-lite"
    gemini_synth_model: str = "gemini-3.5-flash-lite"
    gemini_synth_fallback_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)
    llm_timeout_seconds: int = Field(default=45, ge=5, le=180)

    # Weaviate Cloud
    weaviate_url: str = ""
    weaviate_api_key: str = ""
    weaviate_collection_name: str = "FinSightFilings"
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)

    # Cohere Rerank API
    cohere_api_key: str = ""
    cohere_rerank_model: str = "rerank-v3.5"

    # Retrieval & Guardrail thresholds
    prefetch_top_k: int = Field(default=12, ge=5, le=100)
    rerank_top_n: int = Field(default=5, ge=1, le=20)
    rerank_score_threshold: float = Field(default=0.25, ge=0.0, le=1.0)

    # Read-only SQLite database & Custom Upload Sessions
    sqlite_db_path: Path = Path("data/financials.db")
    session_dir: Path = Path(tempfile.gettempdir()) / "finsight_sessions"
    max_upload_files: int = Field(default=3, ge=1, le=10)
    max_structured_file_mb: int = Field(default=10, ge=1, le=50)
    max_pdf_file_mb: int = Field(default=15, ge=1, le=50)
    max_pdf_pages_per_session: int = Field(default=150, ge=1, le=500)

    # FastAPI & Retry settings
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: str = "https://rexx-dx.github.io,http://localhost:8501,http://localhost:3000,http://127.0.0.1:3000,http://localhost:5500,http://127.0.0.1:5500,http://localhost:8000,null"
    cors_origin_regex: str = r"https://.*\.(streamlit\.app|github\.io)"
    max_retries: int = Field(default=2, ge=0, le=10)
    retry_base_delay_seconds: float = Field(default=0.8, gt=0.0, le=30.0)
    query_cache_ttl_seconds: int = Field(default=300, ge=0, le=3600)
    query_cache_max_entries: int = Field(default=64, ge=0, le=512)

    # Frontend client config
    backend_url: str = "http://localhost:8000"
    request_timeout_seconds: int = Field(default=180, ge=10, le=300)

    @field_validator("sqlite_db_path", mode="before")
    @classmethod
    def _resolve_db_path(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            return (PROJECT_ROOT / path).resolve()
        return path

    @property
    def cors_origin_list(self) -> list[str]:
        """Return parsed list of allowed CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def sqlite_ro_uri(self) -> str:
        """Return SQLite read-only URI (`mode=ro`) for safe query execution."""
        return f"{self.sqlite_db_path.as_uri()}?mode=ro"

    def validate_required_secrets(self, require_cohere: bool = True) -> None:
        """Fail fast with a clear message if required external API keys are missing."""
        missing: list[str] = []
        if not self.gemini_api_key or "your_gemini_api_key" in self.gemini_api_key:
            missing.append("GEMINI_API_KEY")
        if not self.weaviate_url or "your-cluster-id" in self.weaviate_url:
            missing.append("WEAVIATE_URL")
        if not self.weaviate_api_key or "your_weaviate_api_key" in self.weaviate_api_key:
            missing.append("WEAVIATE_API_KEY")
        if require_cohere and (
            not self.cohere_api_key or "your_cohere_api_key" in self.cohere_api_key
        ):
            missing.append("COHERE_API_KEY")

        if missing:
            raise ValueError(
                "Missing required environment variables: " + ", ".join(missing)
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
