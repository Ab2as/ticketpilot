"""POST /tickets runs the agent; GET /tickets/{id}/stream streams its steps as SSE."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.events import RunEventBus
from app.agents.mcp_client import McpConfigError, ToolClient
from app.models.support import AgentRun, Ticket
from tests.agents.fakes import FakeLLM, reply_step, tool_step
from tests.api.conftest import make_runner

DEMO_EMAIL = "demo1@example.com"
NEW_TICKET = {"customer_email": DEMO_EMAIL, "subject": "Late order", "body": "Where is it?"}


def _sse_events(body: str) -> list[dict[str, Any]]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ")
    ]


async def _load(
    sessionmaker: async_sessionmaker[AsyncSession], ticket_id: str
) -> tuple[Ticket, AgentRun]:
    async with sessionmaker() as session:
        ticket = await session.get_one(Ticket, uuid.UUID(ticket_id))
        run = (await session.scalars(select(AgentRun).where(AgentRun.ticket_id == ticket.id))).one()
        return ticket, run


async def test_post_creates_ticket_and_saves_agent_run(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLM([tool_step("get_orders", limit=2), reply_step("Your order is on its way.")])
    client = api(make_runner(sessionmaker, llm))

    response = await client.post("/tickets", json=NEW_TICKET)

    assert response.status_code == 202
    ticket, run = await _load(sessionmaker, response.json()["ticket_id"])
    assert ticket.status == "in_progress"
    assert [s["type"] for s in run.steps] == [
        "thought",
        "tool_call",
        "tool_result",
        "thought",
        "reply",
    ]
    assert run.steps[1]["args"]["customer_id"] == str(ticket.customer_id)
    assert run.graph_state["outcome"] == "replied"
    assert run.graph_state["draft_reply"] == "Your order is on its way."
    assert (run.tokens_in, run.tokens_out) == (20, 10)
    assert run.latency_ms >= 0


async def test_ticket_ids_are_random_uuids(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLM([reply_step("One."), reply_step("Two.")])
    client = api(make_runner(sessionmaker, llm))

    first = uuid.UUID((await client.post("/tickets", json=NEW_TICKET)).json()["ticket_id"])
    second = uuid.UUID((await client.post("/tickets", json=NEW_TICKET)).json()["ticket_id"])

    assert first.version == 4 and second.version == 4
    assert first != second


async def test_unknown_email_is_404_and_creates_nothing(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    client = api(make_runner(sessionmaker, FakeLLM([])))
    async with sessionmaker() as session:
        before = len((await session.scalars(select(Ticket.id))).all())

    response = await client.post("/tickets", json=NEW_TICKET | {"customer_email": "x@nowhere.test"})

    assert response.status_code == 404
    assert "x@nowhere.test" not in response.text
    async with sessionmaker() as session:
        assert len((await session.scalars(select(Ticket.id))).all()) == before


async def test_invalid_body_is_422(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    client = api(make_runner(sessionmaker, FakeLLM([])))

    response = await client.post("/tickets", json=NEW_TICKET | {"body": ""})

    assert response.status_code == 422


async def test_mcp_not_configured_gives_needs_human_and_escalates(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    @asynccontextmanager
    async def broken() -> AsyncIterator[ToolClient]:
        raise McpConfigError("MCP_AUTH_TOKEN is missing")
        yield  # pragma: no cover

    client = api(make_runner(sessionmaker, FakeLLM([]), tools_factory=broken))

    response = await client.post("/tickets", json=NEW_TICKET)

    ticket, run = await _load(sessionmaker, response.json()["ticket_id"])
    assert ticket.status == "escalated"
    assert run.graph_state["outcome"] == "needs_human"
    assert run.graph_state["reason"] == "tools_unavailable"


async def test_stream_replays_finished_run_from_database(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLM([tool_step("get_customer"), reply_step("All good.")])
    client = api(make_runner(sessionmaker, llm))
    ticket_id = (await client.post("/tickets", json=NEW_TICKET)).json()["ticket_id"]

    response = await client.get(f"/tickets/{ticket_id}/stream")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(response.text)
    assert [e["type"] for e in events] == [
        "thought",
        "tool_call",
        "tool_result",
        "thought",
        "reply",
        "done",
    ]
    assert events[-1]["outcome"] == "replied"
    assert events[-1]["draft_reply"] == "All good."


async def test_stream_follows_a_live_run(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    bus = RunEventBus()
    client = api(make_runner(sessionmaker, FakeLLM([]), bus=bus))
    async with sessionmaker() as session:
        ticket_id = (await session.scalars(select(Ticket.id).limit(1))).one()
    bus.open(ticket_id)
    await bus.publish(ticket_id, {"type": "thought", "text": "a"})

    request = asyncio.create_task(client.get(f"/tickets/{ticket_id}/stream"))
    await asyncio.sleep(0.05)
    await bus.publish(ticket_id, {"type": "done", "outcome": "replied"})
    await bus.close(ticket_id)
    response = await request

    assert [e["type"] for e in _sse_events(response.text)] == ["thought", "done"]


async def test_stream_unknown_ticket_is_404(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    client = api(make_runner(sessionmaker, FakeLLM([])))

    response = await client.get(f"/tickets/{uuid.uuid4()}/stream")

    assert response.status_code == 404


async def test_unexpected_crash_still_saves_run_and_escalates(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLM([RuntimeError("bug in a node")])
    client = api(make_runner(sessionmaker, llm))

    response = await client.post("/tickets", json=NEW_TICKET)

    ticket, run = await _load(sessionmaker, response.json()["ticket_id"])
    assert ticket.status == "escalated"
    assert run.graph_state["outcome"] == "needs_human"
    assert run.graph_state["reason"] == "internal_error"
