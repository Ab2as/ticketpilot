"""Bearer-token auth on the HTTP endpoint, and refusal to start without a strong token."""

import logging
from collections.abc import Callable, MutableMapping
from typing import Any

import httpx2
import pytest
from mcp.client import Client
from pydantic import SecretStr
from starlette.types import Receive, Scope, Send

from app.core.config import Settings, get_settings
from ticketpilot_mcp import server as server_module
from ticketpilot_mcp.auth import AuthConfigError, BearerAuthMiddleware, require_auth_token

pytestmark = pytest.mark.anyio

HttpFactory = Callable[[dict[str, str | bytes]], httpx2.AsyncClient]

INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-11-25",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
JSON_HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
WRONG_TOKEN = "wrong-token-that-is-long-enough-0123456789"


async def _post(
    http_factory: HttpFactory, extra_headers: dict[str, str | bytes]
) -> httpx2.Response:
    async with http_factory({**JSON_HEADERS, **extra_headers}) as http:
        return await http.post("/mcp", json=INITIALIZE)


def _assert_unauthorized(response: httpx2.Response) -> None:
    assert response.status_code == 401
    assert response.text == "Unauthorized"
    assert response.headers["www-authenticate"] == "Bearer"


# --- HTTP auth ---


async def test_missing_header_is_401(http_factory: HttpFactory) -> None:
    _assert_unauthorized(await _post(http_factory, {}))


async def test_wrong_token_is_401(http_factory: HttpFactory) -> None:
    _assert_unauthorized(await _post(http_factory, {"Authorization": f"Bearer {WRONG_TOKEN}"}))


async def test_token_without_bearer_scheme_is_401(
    http_factory: HttpFactory, auth_token: str
) -> None:
    _assert_unauthorized(await _post(http_factory, {"Authorization": auth_token}))


async def test_non_ascii_header_is_401_not_500(http_factory: HttpFactory) -> None:
    header = "Bearer tökén-ünïcødé-✓".encode()

    _assert_unauthorized(await _post(http_factory, {"Authorization": header}))


async def test_missing_and_wrong_token_responses_are_identical(http_factory: HttpFactory) -> None:
    missing = await _post(http_factory, {})
    wrong = await _post(http_factory, {"Authorization": f"Bearer {WRONG_TOKEN}"})

    assert (missing.status_code, missing.text) == (wrong.status_code, wrong.text)
    assert dict(missing.headers) == dict(wrong.headers)


async def test_correct_token_reaches_the_tools(client: Client) -> None:
    tools = (await client.list_tools()).tools

    assert len(tools) == 7  # 5 read tools + issue_refund, record_risk


async def test_tokens_never_appear_in_logs(
    http_factory: HttpFactory, auth_token: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    await _post(http_factory, {"Authorization": f"Bearer {WRONG_TOKEN}"})
    await _post(http_factory, {"Authorization": f"Bearer {auth_token}"})

    assert WRONG_TOKEN not in caplog.text
    assert auth_token not in caplog.text


# --- startup checks ---


def _settings(token: str | None) -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://x/y",
        mcp_auth_token=SecretStr(token) if token is not None else None,
    )


def test_strong_token_is_accepted() -> None:
    token = "a" * 32

    assert require_auth_token(_settings(token)) == token


def test_missing_token_is_refused() -> None:
    with pytest.raises(AuthConfigError, match="MCP_AUTH_TOKEN"):
        require_auth_token(_settings(None))


def test_short_token_is_refused_without_echoing_it() -> None:
    token = "short-secret-value-31-chars-xyz"
    assert len(token) == 31

    with pytest.raises(AuthConfigError) as exc_info:
        require_auth_token(_settings(token))

    assert token not in str(exc_info.value)


def test_token_is_hidden_in_settings_repr() -> None:
    token = "b" * 40

    assert token not in repr(_settings(token))


def test_server_refuses_to_start_with_a_short_token(monkeypatch: pytest.MonkeyPatch) -> None:
    token = "too-short-token"
    monkeypatch.setenv("MCP_AUTH_TOKEN", token)
    get_settings.cache_clear()
    try:
        with pytest.raises(SystemExit) as exc_info:
            server_module.main()
    finally:
        get_settings.cache_clear()

    assert "MCP_AUTH_TOKEN" in str(exc_info.value.code)
    assert token not in str(exc_info.value.code)


async def test_websocket_scope_is_refused_without_reaching_the_app(auth_token: str) -> None:
    reached: list[str] = []
    sent: list[dict[str, Any]] = []

    async def inner_app(scope: Scope, receive: Receive, send: Send) -> None:
        reached.append(scope["type"])

    async def receive() -> dict[str, Any]:
        return {"type": "websocket.connect"}

    async def send(message: MutableMapping[str, Any]) -> None:
        sent.append(dict(message))

    scope = {"type": "websocket", "headers": [(b"authorization", f"Bearer {auth_token}".encode())]}
    await BearerAuthMiddleware(inner_app, auth_token)(scope, receive, send)

    assert reached == []
    assert sent == [{"type": "websocket.close", "code": 1008}]
