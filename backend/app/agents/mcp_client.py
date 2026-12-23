"""The agent's connection to the TicketPilot MCP server (read-only tools).

Every HTTP request carries `Authorization: Bearer <MCP_AUTH_TOKEN>`. The token check lives
here, not in docker-compose, so a missing token stops only the agent, not every service.
"""

import json
from contextlib import AsyncExitStack
from types import TracebackType
from typing import Any, Protocol, Self

import httpx2
from mcp.client import Client
from mcp.client.streamable_http import streamable_http_client
from mcp_types import TextContent
from pydantic import BaseModel, SecretStr

# Same rule as the MCP server (mcp_server/ticketpilot_mcp/auth.py).
MIN_TOKEN_LENGTH = 32


class ToolResult(BaseModel):
    """What a tool returned: data on success, a message the LLM may see on a tool error."""

    ok: bool
    data: Any = None
    error: str | None = None


class ToolUnavailableError(RuntimeError):
    """The tool could not be reached (network, auth, protocol). Worth a retry, then escalate."""


class McpConfigError(RuntimeError):
    """The client is misconfigured, e.g. MCP_AUTH_TOKEN is missing. Never contains the token."""


class ToolClient(Protocol):
    async def call(self, name: str, args: dict[str, Any]) -> ToolResult: ...


def _text_of(content: list[Any]) -> str:
    return "\n".join(block.text for block in content if isinstance(block, TextContent))


class McpToolClient:
    """One MCP session over streamable HTTP. Use as `async with McpToolClient(...) as tools:`."""

    def __init__(
        self,
        url: str,
        token: SecretStr | None,
        *,
        timeout_seconds: float,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        raw = token.get_secret_value() if token is not None else ""
        if len(raw) < MIN_TOKEN_LENGTH:
            raise McpConfigError(
                f"MCP_AUTH_TOKEN is missing or shorter than {MIN_TOKEN_LENGTH} characters; "
                "the agent cannot call MCP tools."
            )
        self._url = url
        self._token = SecretStr(raw)
        self._timeout = timeout_seconds
        self._transport = transport  # tests pass an in-process ASGI transport
        self._stack: AsyncExitStack | None = None
        self._client: Client | None = None

    def __repr__(self) -> str:
        return f"McpToolClient(url={self._url!r})"

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token.get_secret_value()}"}

    async def __aenter__(self) -> Self:
        stack = AsyncExitStack()
        try:
            http = await stack.enter_async_context(
                httpx2.AsyncClient(
                    headers=self.headers, timeout=self._timeout, transport=self._transport
                )
            )
            transport = streamable_http_client(self._url, http_client=http)
            self._client = await stack.enter_async_context(Client(transport))
        except BaseException as exc:
            # Also on cancellation, which is how a caller's timeout arrives.
            await stack.aclose()
            if not isinstance(exc, Exception):
                raise
            raise ToolUnavailableError(f"MCP connect failed: {type(exc).__name__}") from exc
        self._stack = stack
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = None
        self._client = None

    async def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        if self._client is None:
            raise RuntimeError("McpToolClient used outside 'async with'")
        try:
            result = await self._client.call_tool(name, args, read_timeout_seconds=self._timeout)
        except Exception as exc:
            # Network, auth (401), Host check (421) or protocol errors: not the LLM's concern.
            raise ToolUnavailableError(f"MCP call failed: {type(exc).__name__}") from exc
        if result.is_error:
            return ToolResult(ok=False, error=_text_of(result.content) or "tool error")
        if result.structured_content is not None:
            return ToolResult(ok=True, data=result.structured_content)
        text = _text_of(result.content)
        try:
            return ToolResult(ok=True, data=json.loads(text))
        except ValueError:
            return ToolResult(ok=True, data=text)
