"""Settings validation: allowed ENV values and the REFERENCE_NOW guard."""

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from app.core.config import Settings

PINNED = datetime(2026, 12, 1, tzinfo=UTC)


def _settings(**overrides: Any) -> Settings:
    url = "postgresql+asyncpg://u:p@localhost/db"
    return Settings(database_url=url, _env_file=None, **overrides)  # type: ignore[call-arg]


@pytest.mark.parametrize("env", ["local", "test", "demo", "prod"])
def test_env_accepts_the_four_environments(env: str) -> None:
    assert _settings(env=env).env == env


def test_default_model_is_the_one_that_passed_the_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # docs/model-comparison.md: llama3.2 resolved none of the nine demo tickets.
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert _settings().ollama_model == "qwen2.5:7b"


def test_env_rejects_unknown_values() -> None:
    with pytest.raises(ValidationError):
        _settings(env="staging")


def test_reference_now_is_refused_in_prod() -> None:
    with pytest.raises(ValidationError, match="REFERENCE_NOW"):
        _settings(env="prod", reference_now=PINNED)


def test_reference_now_from_environment_is_refused_in_prod(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV", "prod")
    monkeypatch.setenv("REFERENCE_NOW", "2026-12-01T00:00:00Z")

    with pytest.raises(ValidationError, match="REFERENCE_NOW"):
        _settings()


def test_prod_without_reference_now_is_fine() -> None:
    assert _settings(env="prod").reference_now is None


@pytest.mark.parametrize("env", ["local", "test", "demo"])
def test_reference_now_is_allowed_outside_prod(env: str) -> None:
    assert _settings(env=env, reference_now=PINNED).reference_now == PINNED
