from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from environment variables (and `.env` if present)."""

    # Repo-root .env is found whether the app runs from the root or from backend/.
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")

    env: Literal["local", "test", "prod"] = "local"
    log_level: str = "INFO"

    database_url: str

    llm_provider: str = "ollama"
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"


@lru_cache
def get_settings() -> Settings:
    return Settings()
