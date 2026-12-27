"""Which pages may send a request that changes something."""

from typing import Any

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from starlette.requests import Request

from app.core.config import Settings
from app.demo.origin import OriginConfigError, check_origin, require_allowed_origins

ALLOWED = "https://demo.example.com"


def _settings(**values: Any) -> Settings:
    return Settings(
        database_url="postgresql+asyncpg://unused/unused",
        _env_file=None,  # type: ignore[call-arg]
        **values,
    )


def _request(*origins: str) -> Request:
    headers = [(b"origin", origin.encode()) for origin in origins]
    return Request({"type": "http", "headers": headers})


def test_an_allowed_origin_passes() -> None:
    check_origin(_request(ALLOWED), _settings(allowed_origins=[ALLOWED]))


@pytest.mark.parametrize(
    "origins",
    [
        [],
        [""],
        ["null"],
        ["https://evil.example"],
        ["http://demo.example.com"],
        ["https://demo.example.com:8443"],
        ["https://demo.example.com.evil.example"],
        ["https://demo.example.com/"],
        [ALLOWED, "https://evil.example"],
    ],
)
def test_every_other_origin_is_the_same_403(origins: list[str]) -> None:
    with pytest.raises(HTTPException) as refused:
        check_origin(_request(*origins), _settings(allowed_origins=[ALLOWED]))
    assert refused.value.status_code == 403
    assert "evil" not in str(refused.value.detail)


@pytest.mark.parametrize(
    "bad", ["*", "null", "", "demo.example.com", "https://*.example.com", "https://a.example/x"]
)
def test_only_exact_origins_can_be_configured(bad: str) -> None:
    with pytest.raises(ValidationError):
        _settings(allowed_origins=[ALLOWED, bad])


def test_a_trailing_slash_and_capitals_are_forgiven_in_the_config() -> None:
    assert _settings(allowed_origins=["https://Demo.Example.com/"]).allowed_origins == [ALLOWED]


@pytest.mark.parametrize("env", ["demo", "prod"])
@pytest.mark.parametrize("origins", [{}, {"allowed_origins": []}])
def test_a_public_env_needs_its_own_origins(env: str, origins: dict[str, Any]) -> None:
    # Unset too: the default only suits a developer machine.
    with pytest.raises(OriginConfigError, match="ALLOWED_ORIGINS"):
        require_allowed_origins(_settings(env=env, **origins))
    require_allowed_origins(_settings(env=env, allowed_origins=[ALLOWED]))


@pytest.mark.parametrize("env", ["demo", "prod"])
def test_a_star_is_refused_from_the_environment(env: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOWED_ORIGINS", '["*"]')
    with pytest.raises(ValidationError):
        _settings(env=env)


def test_local_works_without_configuration() -> None:
    settings = _settings(env="local")
    require_allowed_origins(settings)
    assert settings.allowed_origins == ["http://localhost:5173", "http://localhost:8000"]
