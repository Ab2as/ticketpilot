"""A request that changes something for a visitor must come from an allowed page."""

import re
import uuid

import pytest
from fastapi.routing import iter_route_contexts
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.main import app
from tests.api.conftest import NewVisitor, add_action

Sessions = async_sessionmaker[AsyncSession]


def _changing_visitor_routes() -> list[tuple[str, str]]:
    """Every route a visitor can call, also ones added later, except the reading ones."""
    return sorted(
        (method, path)
        for route in iter_route_contexts(app.routes)
        if (path := getattr(route, "path", None) or "").startswith(("/demo", "/tickets"))
        for method in (getattr(route, "methods", None) or set()) - {"GET", "HEAD", "OPTIONS"}
    )


def test_the_routes_are_found() -> None:
    assert _changing_visitor_routes() == [
        ("POST", "/demo/actions/{action_id}/approve"),
        ("POST", "/demo/actions/{action_id}/reject"),
        ("POST", "/demo/actions/{action_id}/undo"),
        ("POST", "/demo/start"),
        ("POST", "/tickets"),
    ]


@pytest.mark.parametrize(("method", "path"), _changing_visitor_routes())
@pytest.mark.parametrize("origin", [None, "null", "https://evil.example"])
async def test_a_missing_or_wrong_origin_is_403_and_changes_nothing(
    api: NewVisitor, sessionmaker: Sessions, method: str, path: str, origin: str | None
) -> None:
    client = await api()
    _, action_id = await add_action(sessionmaker, client.customers["duplicate_charge"])
    body = {"customer_id": str(client.customers["duplicate_charge"]), "subject": "s", "body": "b"}
    snapshot = text(
        "SELECT (SELECT count(*) FROM tickets), (SELECT count(*) FROM demo_sessions), "
        "(SELECT count(*) FROM demo_usage), (SELECT status FROM actions WHERE id = :a)"
    )
    async with sessionmaker() as session:
        before = (await session.execute(snapshot, {"a": action_id})).one()
    del client.headers["Origin"]
    if origin is not None:
        client.headers["Origin"] = origin

    response = await client.request(
        method,
        path.format(action_id=action_id),
        json=body if path == "/tickets" else {},
    )

    assert response.status_code == 403
    assert "set-cookie" not in response.headers
    async with sessionmaker() as session:
        assert (await session.execute(snapshot, {"a": action_id})).one() == before


async def test_reading_needs_no_origin(api: NewVisitor) -> None:
    client = await api()
    del client.headers["Origin"]  # as browsers do for a same-origin GET

    assert (await client.get("/tickets")).status_code == 200


async def test_the_admin_routes_use_a_token_and_need_no_origin(api: NewVisitor) -> None:
    client = await api()
    del client.headers["Origin"]
    url = re.sub("{.*}", str(uuid.uuid4()), "/admin/actions/{id}/approve")

    assert (await client.post(url, json={})).status_code == 401
