"""Every route needs the visitor session or the admin token, or is on the short public list."""

import re
import uuid

from fastapi import APIRouter, FastAPI
from fastapi.routing import iter_route_contexts
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings, get_settings
from app.main import app
from tests.api.conftest import ORIGIN

PUBLIC = {
    "/health",
    "/demo/start",
    "/openapi.json",
    "/docs",
    "/docs/oauth2-redirect",
    "/redoc",
}


async def _open_routes(target: FastAPI) -> set[str]:
    """Routes that answer anything but 401 to a caller without credentials."""
    found = set()
    transport = ASGITransport(app=target, raise_app_exceptions=False)
    # From an allowed page, or every visitor route would answer 403 before it looks at the session.
    app.dependency_overrides[get_settings] = lambda: Settings(
        database_url="postgresql+asyncpg://unused/unused", allowed_origins=[ORIGIN]
    )
    async with AsyncClient(
        transport=transport, base_url="https://test", headers={"Origin": ORIGIN}
    ) as client:
        for route in iter_route_contexts(target.routes):
            path, methods = getattr(route, "path", None), getattr(route, "methods", None)
            if path in PUBLIC:
                continue
            # No methods: a mount or a websocket, which this test cannot vouch for.
            if not path or not methods:
                found.add(f"unknown kind of route: {path}")
                continue
            url = re.sub(r"{[^}]*}", str(uuid.uuid4()), path)
            for method in methods - {"HEAD"}:
                if (await client.request(method, url)).status_code != 401:
                    found.add(f"{method} {path}")
    app.dependency_overrides.clear()
    return found


async def test_every_route_is_protected_or_public() -> None:
    paths = {getattr(route, "path", None) for route in iter_route_contexts(app.routes)}

    # The walk really reaches the routes of the included routers.
    assert {"/tickets", "/demo/actions/{action_id}/undo", "/admin/actions/pending"} <= paths
    assert await _open_routes(app) == set()


async def test_an_unprotected_route_would_be_found() -> None:
    router = APIRouter(prefix="/new")

    @router.get("/{thing}")
    async def forgotten(thing: str) -> str:
        return thing

    target = FastAPI()
    target.include_router(router)
    target.mount("/files", FastAPI())

    assert await _open_routes(target) == {"GET /new/{thing}", "unknown kind of route: /files"}
