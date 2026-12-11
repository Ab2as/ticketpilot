from datetime import datetime
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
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
    # Model for the triage node. Unset means the provider's default model (the one the
    # resolver uses), so a smaller, cheaper model can be swapped in later without code changes.
    llm_model_triage: str | None = None

    # MCP server (mcp_server/). Allowed Host headers guard the HTTP endpoint against DNS rebinding.
    mcp_host: str = "127.0.0.1"
    mcp_port: int = Field(default=8001, ge=1, le=65535)
    mcp_allowed_hosts: list[str] = ["localhost:*", "127.0.0.1:*"]
    mcp_statement_timeout_ms: int = Field(default=5000, gt=0)
    # Bearer token for the MCP endpoint. Optional here (the API loads this too); the MCP
    # server refuses to start without a strong one. SecretStr keeps it out of reprs and logs.
    mcp_auth_token: SecretStr | None = None
    # Where the API's agent reaches the MCP server (in Docker: http://mcp-server:8001/mcp).
    mcp_url: str = "http://127.0.0.1:8001/mcp"
    mcp_tool_timeout_seconds: float = Field(default=10.0, gt=0)
    # Demo clock. The seed data is fixed around 2026-12-01 (seed.data.ANCHOR), so time-window
    # counts such as get_customer's refunds_last_30_days would drift as real time passes. Set
    # REFERENCE_NOW to the anchor to keep the seeded demo consistent. Unset (the default) means
    # the real clock. Read only by ticketpilot_mcp.clock.now(); never use it for anything else.
    reference_now: datetime | None = None

    @field_validator("reference_now", mode="before")
    @classmethod
    def _empty_reference_now_is_unset(cls, value: object) -> object:
        # docker-compose passes "" when REFERENCE_NOW is not set in .env.
        return None if value == "" else value

    # Agent limits: LLM decisions per run, retries for transient tool/LLM failures.
    agent_max_steps: int = Field(default=6, ge=1, le=20)
    agent_max_retries: int = Field(default=2, ge=0, le=5)
    agent_retry_backoff_seconds: float = Field(default=0.5, ge=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
