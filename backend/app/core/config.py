import re
from datetime import datetime
from functools import lru_cache
from ipaddress import IPv4Network, IPv6Network
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ORIGIN = re.compile(r"https?://[a-z0-9.-]+(:[0-9]{1,5})?")


class Settings(BaseSettings):
    """Application settings, loaded from environment variables (and `.env` if present)."""

    # Repo-root .env is found whether the app runs from the root or from backend/.
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")

    # local: a developer machine. test: the test suites. demo: the portfolio demo on AWS,
    # synthetic data only (may seed and may use REFERENCE_NOW). prod: real data; seeding and
    # REFERENCE_NOW are refused.
    env: Literal["local", "test", "demo", "prod"] = "local"
    log_level: str = "INFO"

    database_url: str

    llm_provider: str = "ollama"
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    # Model for the triage node. Unset means the provider's default model (the one the
    # resolver uses), so a smaller, cheaper model can be swapped in later without code changes.
    llm_model_triage: str | None = None
    # Model for the reviewer node. Unset means the provider's default model.
    llm_model_reviewer: str | None = None
    # Context window requested on every LLM call. The reviewer refuses input that may not fit.
    # Must not be larger than what any configured model supports: the provider would lower it
    # without an error. Below the minimum the reviewer's own prompt leaves no room for a ticket.
    llm_context_tokens: int = Field(default=16_384, ge=8192)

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
    # Bearer token for the admin endpoints (app/core/admin_auth.py). Optional here because the
    # MCP server and scripts load these settings too; the API refuses to start without one.
    admin_api_token: SecretStr | None = None
    # Demo clock. The seed data is fixed around 2026-12-01 (seed.data.ANCHOR), so time-window
    # counts such as get_customer's refunds_last_30_days would drift as real time passes. Set
    # REFERENCE_NOW to the anchor to keep the seeded demo consistent. Unset (the default) means
    # the real clock. Allowed with ENV=local, test or demo; refused at startup with ENV=prod,
    # where a frozen clock would undercount recent refunds. Read only by
    # ticketpilot_mcp.clock.now(); never use it for anything else.
    reference_now: datetime | None = None

    @field_validator("reference_now", mode="before")
    @classmethod
    def _empty_reference_now_is_unset(cls, value: object) -> object:
        # docker-compose passes "" when REFERENCE_NOW is not set in .env.
        return None if value == "" else value

    @model_validator(mode="after")
    def _no_demo_clock_in_prod(self) -> "Settings":
        if self.env == "prod" and self.reference_now is not None:
            raise ValueError("REFERENCE_NOW is a demo clock and must not be set when ENV=prod")
        return self

    # Agent limits: LLM decisions per run, retries for transient tool/LLM failures.
    agent_max_steps: int = Field(default=6, ge=1, le=20)
    agent_max_retries: int = Field(default=2, ge=0, le=5)
    agent_retry_backoff_seconds: float = Field(default=0.5, ge=0)
    # Total time for one run, checked between steps: a step that has begun is finished, so a
    # refund is never cut off. After it a person takes the ticket.
    agent_run_time_limit_seconds: float = Field(default=300, gt=0)
    # Hard limit: the graph executes a refund on its own only up to this amount (₹2,000).
    # Larger refunds go to a human.
    agent_auto_refund_cap_paise: int = Field(default=200_000, gt=0)

    # Limits of the public demo (app/demo/limits.py). Hours and days are rolling windows.
    demo_tickets_per_visitor_hour: int = Field(default=10, ge=1)
    demo_tickets_per_ip_hour: int = Field(default=20, ge=1)
    demo_tickets_per_ip_day: int = Field(default=40, ge=1)
    demo_tickets_per_day: int = Field(default=200, ge=1)
    demo_runs_per_visitor: int = Field(default=1, ge=1)
    # Below demo_runs_total, or one person without a cookie could take every run.
    demo_runs_per_ip: int = Field(default=1, ge=1)
    demo_runs_total: int = Field(default=2, ge=1)
    demo_starts_per_ip_hour: int = Field(default=5, ge=1)
    demo_starts_per_ip_day: int = Field(default=10, ge=1)
    demo_active_visitors: int = Field(default=200, ge=1)
    demo_streams_per_visitor: int = Field(default=3, ge=1)
    demo_session_hours: int = Field(default=4, ge=1)
    # A running agent renews its slot; after a crash the slot is free again this much later.
    demo_run_slot_seconds: float = Field(default=120, gt=0)

    # How often the API deletes expired visitors, and looks for runs that were cut off.
    demo_cleanup_interval_seconds: float = Field(default=3600, gt=0)
    demo_recovery_interval_seconds: float = Field(default=120, gt=0)

    # What one request may send. The subject's column holds 300 characters.
    max_request_body_bytes: int = Field(default=65_536, ge=1024)
    ticket_subject_max_chars: int = Field(default=300, ge=1, le=300)
    ticket_body_max_chars: int = Field(default=5000, ge=1)

    # Pages that may act for a visitor (app/demo/origin.py): exact origins, never "*". The default
    # suits a developer machine; the API does not start with ENV=demo or prod until this is set.
    allowed_origins: list[str] = ["http://localhost:5173", "http://localhost:8000"]
    # Networks of the proxies in front of the API. Only they are believed about the caller's IP
    # (X-Forwarded-For). MUST be set behind CloudFront or any other proxy: otherwise all visitors
    # have the proxy's IP and share the limits per IP.
    trusted_proxies: list[IPv4Network | IPv6Network] = []

    @field_validator("allowed_origins")
    @classmethod
    def _exact_origins(cls, origins: list[str]) -> list[str]:
        origins = [origin.lower().removesuffix("/") for origin in origins]
        for origin in origins:
            if not _ORIGIN.fullmatch(origin):
                raise ValueError('an origin looks like https://example.com, and "*" is not allowed')
        return origins


@lru_cache
def get_settings() -> Settings:
    return Settings()
