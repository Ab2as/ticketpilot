"""Throwaway Postgres databases for tests. Shared by the backend and mcp_server test suites."""

import asyncio
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

from alembic import command
from app.core.config import get_settings
from seed.run import seed_database

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _admin_url() -> str:
    """URL of an existing database we can use to create and drop throwaway test databases."""
    return os.environ.get("TEST_DATABASE_URL") or get_settings().database_url


async def _execute_autocommit(url: str, statement: str) -> None:
    engine = create_async_engine(url, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as conn:
            await conn.execute(text(statement))
    finally:
        await engine.dispose()


@contextmanager
def temporary_database() -> Iterator[str]:
    """Create an empty, uniquely named Postgres database; drop it on exit. Skips if unreachable."""
    admin_url = _admin_url()
    db_name = f"ticketpilot_test_{uuid.uuid4().hex[:12]}"
    try:
        asyncio.run(_execute_autocommit(admin_url, f'CREATE DATABASE "{db_name}"'))
    except OSError as exc:
        pytest.skip(f"Postgres not reachable at the test database URL: {exc}")

    try:
        yield make_url(admin_url).set(database=db_name).render_as_string(hide_password=False)
    finally:
        asyncio.run(
            _execute_autocommit(admin_url, f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)')
        )


def alembic_config(database_url: str) -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.attributes["database_url"] = database_url
    return cfg


def migrate(database_url: str) -> None:
    command.upgrade(alembic_config(database_url), "head")


def seed(database_url: str) -> None:
    asyncio.run(seed_database(database_url, env="test"))
