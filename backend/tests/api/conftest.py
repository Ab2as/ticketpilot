"""Fixtures for API tests: one seeded database per module, the agent with fakes."""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient, Response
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
from app.core.config import Settings, get_settings
from app.core.db import get_session
from app.main import app
from app.models.support import Action, AgentRun, Ticket
from tests.agents.fakes import FakeLLM, FakeTools
from tests.db import migrate, seed, temporary_database
from tests.limits import NO_LIMITS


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
    **settings: Any,
) -> AgentRunner:
    values = {"agent_retry_backoff_seconds": 0, **settings}
    return AgentRunner(
        sessionmaker=sessionmaker,
        llm=llm,
        tools_factory=tools_factory or fake_tools_factory(FakeTools()),
        settings=Settings(database_url="postgresql+asyncpg://unused/unused", **values),
        bus=bus or RunEventBus(),
    )


ORIGIN = "https://page.example"


def use_settings(**settings: Any) -> None:
    values = {
        "env": "test",
        "allowed_origins": [ORIGIN],
        "trusted_proxies": [],
        **NO_LIMITS,
        **settings,
    }
    app.dependency_overrides[get_settings] = lambda: Settings(
        database_url="postgresql+asyncpg://unused/unused", **values
    )


class DemoClient(AsyncClient):
    """A visitor's browser: keeps the session cookie. customers: their ids by scenario key."""

    customers: dict[str, uuid.UUID]

    def __init__(self, ip: str = "192.0.2.1") -> None:
        # https, so that the client sends a Secure cookie back.
        super().__init__(
            transport=ASGITransport(app=app, client=(ip, 1234)),
            base_url="https://test",
            headers={"Origin": ORIGIN},
        )
        self.customers = {}

    async def start_demo(self) -> Response:
        response = await self.post("/demo/start")
        assert response.status_code == 201
        self.customers = {c["key"]: uuid.UUID(c["id"]) for c in response.json()["customers"]}
        return response

    async def new_ticket(self, **changes: Any) -> Response:
        ticket = {
            "customer_id": str(self.customers["duplicate_charge"]),
            "subject": "Late order",
            "body": "Where is it?",
        }
        return await self.post("/tickets", json=ticket | changes)


NewVisitor = Callable[..., Awaitable[DemoClient]]


@pytest.fixture
async def api(sessionmaker: async_sessionmaker[AsyncSession]) -> AsyncIterator[NewVisitor]:
    """Returns new_visitor(runner) -> DemoClient that has started its own demo.

    settings: for the whole app, for example a limit; without them no limit is in the way.
    """

    async def session_override() -> AsyncIterator[AsyncSession]:
        async with sessionmaker() as session:
            yield session

    clients: list[DemoClient] = []

    async def new_visitor(
        runner: AgentRunner | None = None, ip: str = "192.0.2.1", **settings: Any
    ) -> DemoClient:
        runner = runner or make_runner(sessionmaker, FakeLLM([]))
        app.dependency_overrides[get_session] = session_override
        app.dependency_overrides[get_agent_runner] = lambda: runner
        use_settings(**settings)
        client = DemoClient(ip)
        clients.append(client)
        await client.start_demo()
        return client

    yield new_visitor
    for client in clients:
        await client.aclose()
    app.dependency_overrides.clear()


async def add_ticket(
    sessionmaker: async_sessionmaker[AsyncSession], customer_id: uuid.UUID
) -> uuid.UUID:
    """A saved ticket without a run."""
    async with sessionmaker() as session:
        ticket = Ticket(customer_id=customer_id, subject="s", body="b", status="open")
        session.add(ticket)
        await session.commit()
        return ticket.id


async def add_action(
    sessionmaker: async_sessionmaker[AsyncSession],
    customer_id: uuid.UUID,
    status: str = "pending_approval",
    **run_fields: Any,
) -> tuple[uuid.UUID, uuid.UUID]:
    """(ticket_id, action_id) of a refund whose run has finished."""
    ticket_id = await add_ticket(sessionmaker, customer_id)
    async with sessionmaker() as session:
        run = AgentRun(
            ticket_id=ticket_id,
            **{
                "graph_state": {"outcome": "awaiting_approval"},
                "steps": [],
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_micro_usd": 0,
                "latency_ms": 0,
            }
            | run_fields,
        )
        session.add(run)
        await session.flush()
        action = Action(
            run_id=run.id,
            tool="issue_refund",
            idempotency_key=f"secret-key-{uuid.uuid4()}",
            params={"amount_paise": 500, "reason": "model text"},
            risk_score=40,
            status=status,
            error="internal detail",
        )
        session.add(action)
        await session.commit()
        return ticket_id, action.id
