"""The demo clock: REFERENCE_NOW pins "now" for the seeded data; the default is the real clock."""

from datetime import UTC, datetime

import pytest

from app.core.config import Settings
from ticketpilot_mcp.clock import now


def _settings(**overrides: object) -> Settings:
    url = "postgresql+asyncpg://u:p@localhost/db"
    return Settings(database_url=url, _env_file=None, **overrides)  # type: ignore[call-arg]


def test_default_is_the_real_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REFERENCE_NOW", raising=False)
    settings = _settings()

    before = datetime.now(UTC)
    result = now(settings)
    after = datetime.now(UTC)

    assert settings.reference_now is None
    assert before <= result <= after


def test_empty_reference_now_is_the_real_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    # docker-compose passes REFERENCE_NOW="" when it is not set in .env.
    monkeypatch.setenv("REFERENCE_NOW", "")

    assert _settings().reference_now is None


def test_reference_now_pins_the_clock() -> None:
    pinned = datetime(2026, 12, 1, tzinfo=UTC)

    assert now(_settings(reference_now=pinned)) == pinned


def test_reference_now_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REFERENCE_NOW", "2026-12-01T00:00:00Z")

    assert now(_settings()) == datetime(2026, 12, 1, tzinfo=UTC)
