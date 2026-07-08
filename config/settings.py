from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────────────────
    llm_provider: str = Field(default="openai", description="openai | anthropic")
    openai_api_key: str = Field(default="")
    openai_model: str = Field(default="gpt-4o")
    anthropic_api_key: str = Field(default="")
    anthropic_model: str = Field(default="claude-sonnet-4-6")

    # ── Search ────────────────────────────────────────────────────────────────────
    serp_api_key: str = Field(default="")
    youtube_api_key: str = Field(default="")
    github_token: str = Field(default="")

    # ── Data Paths ────────────────────────────────────────────────────────────────
    data_dir: Path = Field(default=Path("data"))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def cleaned_dir(self) -> Path:
        return self.data_dir / "cleaned"

    @property
    def chunks_dir(self) -> Path:
        return self.data_dir / "chunks"

    @property
    def extracted_dir(self) -> Path:
        return self.data_dir / "extracted"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "pipeline.db"

    # ── Pipeline ──────────────────────────────────────────────────────────────────
    max_sources: int = Field(default=500, ge=1)
    max_concurrent_requests: int = Field(default=10, ge=1, le=50)
    request_timeout: int = Field(default=30, ge=5, le=120)
    requests_per_second: float = Field(default=2.0, gt=0.0)

    # ── Logging ───────────────────────────────────────────────────────────────────
    log_level: str = Field(default="INFO")

    # ── Optional Qdrant ───────────────────────────────────────────────────────────
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_collection: str = Field(default="persona_chunks")

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}")
        return upper

    def ensure_dirs(self) -> None:
        for path in [
            self.raw_dir,
            self.cleaned_dir,
            self.chunks_dir,
            self.extracted_dir,
            self.datasets_dir,
            self.logs_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
