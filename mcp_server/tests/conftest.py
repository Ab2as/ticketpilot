"""Fixtures: one seeded database per test session, shared by the read tool tests.

Tests that write (test_refunds.py) use their own database, so this one never changes.
"""

import secrets
from collections.abc import AsyncIterator, Callable, Iterator

import httpx2
import pytest
from mcp.client import Client
from mcp.client.streamable_http import streamable_http_client
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from starlette.types import ASGIApp

from seed.data import ANCHOR, DEMO_CUSTOMERS, DemoCustomer
from tests.db import migrate, seed, temporary_database
from ticketpilot_mcp import actions
from ticketpilot_mcp.db import create_read_only_engine, create_write_engine
from ticketpilot_mcp.kb_search import FullTextKbSearcher
from ticketpilot_mcp.server import build_app, build_server

BASE_URL = "http://127.0.0.1:8001"


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def duplicate_rule_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """For tests about the other refund rules, which refund ordinary payments automatically.

    The rule itself is tested, switched on, in test_auto_refund_rule.py and test_risk_flow.py.
    """

    async def yes(*_: object) -> bool:
        return True

    monkeypatch.setattr(actions, "_is_confirmed_duplicate", yes)


@pytest.fixture(scope="session")
def seeded_db_url() -> Iterator[str]:
    with temporary_database() as url:
        migrate(url)
        seed(url)
        yield url


@pytest.fixture
async def read_only_engine(seeded_db_url: str) -> AsyncIterator[AsyncEngine]:
    engine = create_read_only_engine(seeded_db_url)
    yield engine
    await engine.dispose()


@pytest.fixture
async def write_engine(seeded_db_url: str) -> AsyncIterator[AsyncEngine]:
    engine = create_write_engine(seeded_db_url)
    yield engine
    await engine.dispose()


@pytest.fixture(scope="session")
def auth_token() -> str:
    return secrets.token_hex(32)


@pytest.fixture
async def mcp_app(
    read_only_engine: AsyncEngine, write_engine: AsyncEngine, auth_token: str
) -> AsyncIterator[ASGIApp]:
    """The real HTTP app (auth, Host/Origin checks, MCP transport), served in-process."""
    server = build_server(
        async_sessionmaker(read_only_engine),
        FullTextKbSearcher(),
        write_sessionmaker=async_sessionmaker(write_engine),
        clock=lambda: ANCHOR,
        auto_refund_cap_paise=200_000,
    )
    app = build_app(server, auth_token, allowed_hosts=["127.0.0.1:*"])
    async with server.session_manager.run():
        yield app


@pytest.fixture
def http_factory(mcp_app: ASGIApp) -> Callable[[dict[str, str | bytes]], httpx2.AsyncClient]:
    """Make an HTTP client for the in-process app with the given headers."""

    def make(headers: dict[str, str | bytes]) -> httpx2.AsyncClient:
        # As bytes, so a test can send a non-ASCII header value unchanged.
        raw = {k.encode(): v if isinstance(v, bytes) else v.encode() for k, v in headers.items()}
        return httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=mcp_app), base_url=BASE_URL, headers=raw
        )

    return make


@pytest.fixture
async def client(
    http_factory: Callable[[dict[str, str | bytes]], httpx2.AsyncClient], auth_token: str
) -> AsyncIterator[Client]:
    """MCP client that goes through HTTP and the auth check, like a real caller."""
    async with http_factory({"Authorization": f"Bearer {auth_token}"}) as http:
        transport = streamable_http_client(f"{BASE_URL}/mcp", http_client=http)
        async with Client(transport) as mcp_client:
            yield mcp_client


@pytest.fixture(scope="session")
def demo() -> dict[str, DemoCustomer]:
    """Seeded demo customers by scenario key, e.g. demo["duplicate_charge"]."""
    return {d.key: d for d in DEMO_CUSTOMERS}
