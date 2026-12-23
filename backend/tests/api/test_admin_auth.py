"""The admin bearer token: identical 401s, fail closed, and no start without it."""

import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from app.api.admin_actions import get_approval_service
from app.core.admin_auth import AdminAuthConfigError, require_admin_token
from app.core.config import Settings, get_settings
from app.main import app, lifespan

TOKEN = "t" * 32
ACTION = f"/admin/actions/{uuid.uuid4()}"
ROUTES = [
    ("GET", "/admin/actions/pending"),
    ("POST", f"{ACTION}/approve"),
    ("POST", f"{ACTION}/reject"),
    ("POST", f"{ACTION}/undo"),
]
BAD_HEADERS: list[list[tuple[bytes, bytes]]] = [
    [],
    [(b"authorization", b"Bearer " + b"x" * 32)],
    [(b"authorization", TOKEN.encode())],
    [(b"authorization", b"Basic " + TOKEN.encode())],
    [(b"authorization", b"bearer " + TOKEN.encode())],
    [(b"authorization", b"Bearer " + TOKEN.encode() + b"x")],
    [(b"authorization", "Bearer é".encode())],
    [(b"authorization", b"Bearer " + TOKEN.encode())] * 2,
]


class _NoService:
    """Any use means a request got past the token check."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError("reached the service without a valid token")


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    app.state.admin_api_token = SecretStr(TOKEN)
    app.dependency_overrides[get_approval_service] = _NoService
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client
    app.dependency_overrides.clear()
    del app.state.admin_api_token


def _settings(token: str | None) -> Settings:
    return Settings(database_url="postgresql+asyncpg://unused/unused", admin_api_token=token)


@pytest.mark.parametrize(("method", "path"), ROUTES)
async def test_every_bad_token_gets_the_same_401(
    client: AsyncClient, method: str, path: str
) -> None:
    responses = [await client.request(method, path, headers=h) for h in BAD_HEADERS]
    # Refused before the body is read: broken JSON must not turn into a 422.
    responses.append(await client.request(method, path, content=b"{not json"))

    for response in responses:
        assert response.status_code == 401
        assert response.json() == {"detail": "Unauthorized"}
        assert response.headers["www-authenticate"] == "Bearer"
    assert len({tuple(sorted(r.headers.items())) for r in responses}) == 1


async def test_correct_token_is_let_through(client: AsyncClient) -> None:
    response = await client.post(
        f"{ACTION}/approve", headers={"Authorization": f"Bearer {TOKEN}"}, json={}
    )

    assert response.status_code == 422  # past the check, stopped by body validation


async def test_no_configured_token_refuses_everything(client: AsyncClient) -> None:
    app.state.admin_api_token = None

    for value in ("Bearer ", "Bearer None", f"Bearer {TOKEN}"):
        response = await client.get("/admin/actions/pending", headers={"Authorization": value})
        assert response.status_code == 401


async def test_token_is_never_logged(client: AsyncClient, caplog: Any) -> None:
    with caplog.at_level(logging.DEBUG):
        await client.get("/admin/actions/pending", headers={"Authorization": f"Bearer {TOKEN}x"})

    assert TOKEN not in caplog.text
    assert TOKEN not in repr(_settings(TOKEN))


@pytest.mark.parametrize("token", [None, "", "x" * 31])
def test_weak_token_is_a_config_error(token: str | None) -> None:
    with pytest.raises(AdminAuthConfigError) as exc:
        require_admin_token(_settings(token))

    assert not token or token not in str(exc.value)


def test_admin_token_must_differ_from_the_mcp_token() -> None:
    settings = _settings(TOKEN).model_copy(update={"mcp_auth_token": SecretStr(TOKEN)})

    with pytest.raises(AdminAuthConfigError, match="MCP_AUTH_TOKEN"):
        require_admin_token(settings)


async def test_api_does_not_start_without_a_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://unused/unused")
    monkeypatch.setenv("ADMIN_API_TOKEN", "short")
    get_settings.cache_clear()
    try:
        with pytest.raises(AdminAuthConfigError):
            async with lifespan(app):
                pass
    finally:
        get_settings.cache_clear()
