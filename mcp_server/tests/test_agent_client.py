"""The API's McpToolClient against the real server app, as docker-compose wires them.

The api container calls http://mcp-server:8001/mcp, so the Host header is
"mcp-server:8001". The allowed hosts come from docker-compose.yml itself, so a change there
that would make the server answer 421 fails this test.
"""

import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
import yaml
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker
from starlette.types import ASGIApp

from app.agents.mcp_client import McpToolClient, ToolUnavailableError
from seed.data import ANCHOR, DemoCustomer
from ticketpilot_mcp.kb_search import FullTextKbSearcher
from ticketpilot_mcp.server import build_app, build_server

COMPOSE_FILE = Path(__file__).resolve().parents[2] / "docker-compose.yml"
DOCKER_URL = "http://mcp-server:8001/mcp"
LOCAL_URL = "http://127.0.0.1:8001/mcp"

pytestmark = pytest.mark.anyio


def compose_allowed_hosts() -> list[str]:
    compose = yaml.safe_load(COMPOSE_FILE.read_text())
    hosts: list[str] = json.loads(
        compose["services"]["mcp-server"]["environment"]["MCP_ALLOWED_HOSTS"]
    )
    return hosts


def test_compose_gives_api_the_token_and_server_url() -> None:
    api_env = yaml.safe_load(COMPOSE_FILE.read_text())["services"]["api"]["environment"]
    assert api_env["MCP_AUTH_TOKEN"] == "${MCP_AUTH_TOKEN:-}"
    assert api_env["MCP_URL"] == DOCKER_URL


def test_compose_publishes_api_on_localhost_only() -> None:
    api = yaml.safe_load(COMPOSE_FILE.read_text())["services"]["api"]
    assert all(port.startswith("127.0.0.1:") for port in api["ports"])


@pytest.fixture
async def compose_app(
    read_only_engine: AsyncEngine, write_engine: AsyncEngine, auth_token: str
) -> AsyncIterator[ASGIApp]:
    server = build_server(
        async_sessionmaker(read_only_engine),
        FullTextKbSearcher(),
        write_sessionmaker=async_sessionmaker(write_engine),
        clock=lambda: ANCHOR,
        auto_refund_cap_paise=200_000,
    )
    app = build_app(server, auth_token, allowed_hosts=compose_allowed_hosts())
    async with server.session_manager.run():
        yield app


def _client(app: ASGIApp, url: str, token: str) -> McpToolClient:
    return McpToolClient(
        url, SecretStr(token), timeout_seconds=10, transport=httpx2.ASGITransport(app=app)
    )


@pytest.mark.parametrize("url", [DOCKER_URL, LOCAL_URL])
async def test_agent_client_reaches_tools_with_compose_hosts(
    compose_app: ASGIApp, auth_token: str, demo: dict[str, DemoCustomer], url: str
) -> None:
    customer = next(iter(demo.values()))

    async with _client(compose_app, url, auth_token) as tools:
        result = await tools.call("get_customer", {"customer_id": str(customer.id)})

    assert result.ok
    assert result.data["email"] == customer.email


async def test_tool_error_comes_back_as_result_not_exception(
    compose_app: ASGIApp, auth_token: str, demo: dict[str, DemoCustomer]
) -> None:
    customer = next(iter(demo.values()))
    unknown_order = "00000000-0000-4000-8000-000000000000"

    async with _client(compose_app, DOCKER_URL, auth_token) as tools:
        result = await tools.call(
            "get_shipment", {"customer_id": str(customer.id), "order_id": unknown_order}
        )

    assert not result.ok
    assert result.error


async def test_wrong_token_is_refused(compose_app: ASGIApp) -> None:
    with pytest.raises(ToolUnavailableError):
        async with _client(compose_app, DOCKER_URL, "x" * 64):
            pass


async def test_host_outside_allowed_list_is_refused(compose_app: ASGIApp, auth_token: str) -> None:
    with pytest.raises(ToolUnavailableError):
        async with _client(compose_app, "http://evil.example:8001/mcp", auth_token):
            pass
