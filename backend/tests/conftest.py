import asyncio
import os
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import get_settings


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


@pytest.fixture
def empty_database_url() -> Iterator[str]:
    """Create an empty, uniquely named Postgres database and drop it after the test."""
    admin_url = _admin_url()
    db_name = f"ticketpilot_test_{uuid.uuid4().hex[:12]}"
    try:
        asyncio.run(_execute_autocommit(admin_url, f'CREATE DATABASE "{db_name}"'))
    except OSError as exc:
        pytest.skip(f"Postgres not reachable at the test database URL: {exc}")

    yield make_url(admin_url).set(database=db_name).render_as_string(hide_password=False)

    asyncio.run(_execute_autocommit(admin_url, f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)'))
