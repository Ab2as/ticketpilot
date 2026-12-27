"""What the API does by itself: refuses a bad setup, cleans up and recovers in the background."""

import asyncio
import json
import logging
from collections.abc import Iterator
from datetime import timedelta
from typing import Any

import pytest

from app import main
from app.core.config import Settings, get_settings
from app.core.db import get_engine, get_sessionmaker
from app.demo.jobs import run_every
from app.demo.origin import OriginConfigError


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://unused/unused")
    monkeypatch.setenv("ADMIN_API_TOKEN", "a" * 40)
    monkeypatch.setenv("REFERENCE_NOW", "")
    get_settings.cache_clear()
    monkeypatch.setattr(main, "get_settings", lambda: Settings(_env_file=None))  # type: ignore[call-arg]
    yield monkeypatch
    # Or later tests would look for the database of this one.
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_sessionmaker.cache_clear()


@pytest.mark.parametrize("env", ["demo", "prod"])
@pytest.mark.parametrize("origins", [None, "[]"])
async def test_a_public_api_does_not_start_without_origins(
    environment: pytest.MonkeyPatch, env: str, origins: str | None
) -> None:
    environment.setenv("ENV", env)
    environment.delenv("ALLOWED_ORIGINS", raising=False)
    if origins is not None:
        environment.setenv("ALLOWED_ORIGINS", origins)

    with pytest.raises(OriginConfigError):
        async with main.lifespan(main.app):
            pass


async def test_cleanup_and_recovery_run_at_startup_and_end_with_the_api(
    environment: pytest.MonkeyPatch,
) -> None:
    environment.setenv("ENV", "local")
    ran: dict[str, asyncio.Event] = {"cleanup": asyncio.Event(), "recovery": asyncio.Event()}

    async def cleanup(sessionmaker: Any) -> None:
        ran["cleanup"].set()

    async def recovery(sessionmaker: Any) -> None:
        ran["recovery"].set()

    environment.setattr(main, "clean_up", cleanup)
    environment.setattr(main, "fail_interrupted_runs", recovery)
    before = asyncio.all_tasks()

    async with main.lifespan(main.app):
        async with asyncio.timeout(5):
            await asyncio.gather(*(event.wait() for event in ran.values()))
        assert len(asyncio.all_tasks() - before) == 2

    assert asyncio.all_tasks() == before


def test_the_default_intervals() -> None:
    settings = Settings(database_url="postgresql+asyncpg://u/u", _env_file=None)  # type: ignore[call-arg]
    assert settings.demo_cleanup_interval_seconds == 3600
    assert settings.demo_recovery_interval_seconds == 120


async def test_a_job_that_fails_is_logged_and_runs_again(caplog: pytest.LogCaptureFixture) -> None:
    calls = 0

    async def job() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("private database text")

    with caplog.at_level(logging.INFO, logger="ticketpilot.demo"):
        running = asyncio.create_task(run_every(timedelta(seconds=0.01), "cleanup", job))
        async with asyncio.timeout(5):
            while calls < 3:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)

    [record] = caplog.records
    assert json.loads(record.message) == {
        "event": "background_job_failed", "job": "cleanup", "error": "RuntimeError",
    }  # fmt: skip
