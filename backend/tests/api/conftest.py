"""Fixtures for API tests: one seeded database per module, the agent with fakes."""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.agents.events import RunEventBus
from app.agents.mcp_client import ToolClient
from app.agents.runner import AgentRunner, ToolsFactory
from app.api.tickets import get_agent_runner
from app.core.config import Settings
from app.core.db import get_session
from app.main import app
from tests.agents.fakes import FakeLLM, FakeTools
from tests.db import migrate, seed, temporary_database


@pytest.fixture(scope="module")
def api_db_url() -> Iterator[str]:
    with temporary_database() as url:
        migrate(url)
        seed(url)
        yield url


@pytest.fixture
async def engine(api_db_url: str) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(api_db_url)
    yield engine
    await engine.dispose()


@pytest.fixture
def sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


def fake_tools_factory(tools: ToolClient) -> ToolsFactory:
    @asynccontextmanager
    async def factory() -> AsyncIterator[ToolClient]:
        yield tools

    return factory


def make_runner(
    sessionmaker: async_sessionmaker[AsyncSession],
    llm: FakeLLM,
    tools_factory: ToolsFactory | None = None,
    bus: RunEventBus | None = None,
) -> AgentRunner:
    settings = Settings(
        database_url="postgresql+asyncpg://unused/unused", agent_retry_backoff_seconds=0
    )
    return AgentRunner(
        sessionmaker=sessionmaker,
        llm=llm,
        tools_factory=tools_factory or fake_tools_factory(FakeTools()),
        settings=settings,
        bus=bus or RunEventBus(),
    )


@pytest.fixture
async def api(sessionmaker: async_sessionmaker[AsyncSession]) -> AsyncIterator[Any]:
    """Returns use(runner) -> AsyncClient, with the DB session and runner overridden."""

    async def session_override() -> AsyncIterator[AsyncSession]:
        async with sessionmaker() as session:
            yield session

    clients: list[AsyncClient] = []

    def use(runner: AgentRunner) -> AsyncClient:
        app.dependency_overrides[get_session] = session_override
        app.dependency_overrides[get_agent_runner] = lambda: runner
        client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
        clients.append(client)
        return client

    yield use
    for client in clients:
        await client.aclose()
    app.dependency_overrides.clear()
