"""Limits on what one request may send, and on how many streams a visitor keeps open."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator

import pytest
from httpx import Response
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.events import RunEventBus
from app.api.tickets import OPEN_STREAMS
from tests.agents.fakes import FakeLLM
from tests.api.conftest import DemoClient, NewVisitor, add_ticket, make_runner

Sessions = async_sessionmaker[AsyncSession]
MAX_BYTES = 65_536


async def _chunks(data: bytes) -> AsyncIterator[bytes]:
    """Sent without a Content-Length."""
    for start in range(0, len(data), 10_000):
        yield data[start : start + 10_000]


def _ticket(client: DemoClient, **changes: str) -> bytes:
    ticket = {"customer_id": str(client.customers["duplicate_charge"]), "subject": "s", "body": "b"}
    return json.dumps(ticket | changes).encode()


@pytest.mark.parametrize("path", ["/tickets", "/demo/actions/{id}/approve"])
@pytest.mark.parametrize("chunked", [False, True])
async def test_a_body_that_is_too_large_is_413(api: NewVisitor, path: str, chunked: bool) -> None:
    client = await api()
    data = _ticket(client, extra="x" * MAX_BYTES)

    response = await client.post(
        path.format(id=uuid.uuid4()),
        content=_chunks(data) if chunked else data,
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 413
    assert response.json() == {"detail": "The request is too large"}


async def test_the_largest_body_is_still_read(api: NewVisitor) -> None:
    client = await api()
    data = _ticket(client, customer_id=str(uuid.uuid4()))
    data += b" " * (MAX_BYTES - len(data))

    for content in (data, _chunks(data)):
        response = await client.post(
            "/tickets", content=content, headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 404  # read, and then no such customer


@pytest.mark.parametrize(("field", "setting", "default"), [
    ("subject", "ticket_subject_max_chars", 300),
    ("body", "ticket_body_max_chars", 5000),
])  # fmt: skip
async def test_text_lengths_come_from_the_settings(
    api: NewVisitor, field: str, setting: str, default: int
) -> None:
    client = await api()
    nobody = {"customer_id": str(uuid.uuid4())}  # accepted texts end in a 404, without a run

    async def send(length: int) -> Response:
        # Spaces around the text do not count.
        return await client.new_ticket(**nobody, **{field: f"  {'x' * length}  "})

    assert (await send(default)).status_code == 404
    refused = await send(default + 1)
    assert refused.status_code == 422
    [error] = refused.json()["detail"]
    assert (error["type"], error["loc"]) == ("string_too_long", ["body", field])
    assert "xxx" not in refused.text

    client = await api(**{setting: 10})
    assert [(await send(n)).status_code for n in (10, 11)] == [404, 422]


# --- open streams ----------------------------------------------------------------------------


async def _open_streams(expected: int) -> None:
    async with asyncio.timeout(5):
        while sum(OPEN_STREAMS.values()) != expected:  # noqa: ASYNC110
            await asyncio.sleep(0.01)


async def test_open_streams_are_limited_per_visitor(
    api: NewVisitor, sessionmaker: Sessions
) -> None:
    bus = RunEventBus()
    runner = make_runner(sessionmaker, FakeLLM([]), bus=bus)
    other = await api(runner)
    client = await api(runner, demo_streams_per_visitor=2)
    ticket_id = await add_ticket(sessionmaker, client.customers["duplicate_charge"])
    others_id = await add_ticket(sessionmaker, other.customers["duplicate_charge"])
    bus.open(ticket_id)
    url = f"/tickets/{ticket_id}/stream"

    results = [asyncio.create_task(client.get(url)) for _ in range(5)]
    await _open_streams(2)
    done, still_open = await asyncio.wait(results, timeout=1)

    assert (len(done), len(still_open)) == (3, 2)
    for refused in [task.result() for task in done]:
        assert refused.status_code == 429
        assert refused.json()["reason"] == "visitor_limit"
        assert int(refused.headers["retry-after"]) >= 1
    # Someone else is not affected: 404, because that ticket has no run.
    assert (await other.get(f"/tickets/{others_id}/stream")).status_code == 404

    # A restart is still the same visitor.
    old_cookie = client.cookies["demo_session"]
    await client.start_demo()
    new_id = await add_ticket(sessionmaker, client.customers["duplicate_charge"])
    bus.open(new_id)
    assert (await client.get(f"/tickets/{new_id}/stream")).status_code == 429
    assert old_cookie != client.cookies["demo_session"]

    await bus.close(ticket_id)
    assert [(await task).status_code for task in still_open] == [200, 200]
    await bus.close(new_id)
    assert dict(OPEN_STREAMS) == {}


async def test_a_visitor_who_leaves_gives_the_stream_back(
    api: NewVisitor, sessionmaker: Sessions
) -> None:
    bus = RunEventBus()
    client = await api(make_runner(sessionmaker, FakeLLM([]), bus=bus), demo_streams_per_visitor=1)
    ticket_id = await add_ticket(sessionmaker, client.customers["duplicate_charge"])
    bus.open(ticket_id)

    for _ in range(3):
        request = asyncio.create_task(client.get(f"/tickets/{ticket_id}/stream"))
        await _open_streams(1)
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        await _open_streams(0)
