"""McpToolClient config checks.

Calls over HTTP are tested in mcp_server/tests/test_agent_client.py.
"""

import asyncio

import httpx2
import pytest
from pydantic import SecretStr

from app.agents.mcp_client import McpConfigError, McpToolClient


@pytest.mark.parametrize("token", [None, SecretStr(""), SecretStr("short-token")])
def test_missing_or_short_token_is_refused(token: SecretStr | None) -> None:
    with pytest.raises(McpConfigError) as exc_info:
        McpToolClient("http://mcp-server:8001/mcp", token, timeout_seconds=5)

    assert "short-token" not in str(exc_info.value)


def test_token_is_sent_as_bearer_header() -> None:
    token = "t" * 40
    client = McpToolClient("http://mcp-server:8001/mcp", SecretStr(token), timeout_seconds=5)

    assert client.headers == {"Authorization": f"Bearer {token}"}
    assert token not in repr(client)


class _HangingTransport(httpx2.AsyncBaseTransport):
    """Accepts the request and never answers."""

    closed = False

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")

    async def aclose(self) -> None:
        self.closed = True


async def test_timeout_while_connecting_closes_the_http_client() -> None:
    transport = _HangingTransport()
    client = McpToolClient(
        "http://127.0.0.1:8001/mcp", SecretStr("t" * 32), timeout_seconds=60, transport=transport
    )

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.2), client:
            pass

    assert transport.closed
