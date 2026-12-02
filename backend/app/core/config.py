"""Application settings, read from environment variables or backend/.env."""
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    vector_store_dir: Path = Path("data/vector_store")
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str | None = None  # defaults to the model recorded by the notebook
    ollama_timeout: float = 300.0
    top_k: int | None = Field(default=None, ge=1, le=10)
    min_similarity: float | None = Field(default=None, ge=-1, le=1)
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    log_level: str = "INFO"

    @property
    def vector_store_path(self) -> Path:
        path = self.vector_store_dir
        return path if path.is_absolute() else BACKEND_DIR / path

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
