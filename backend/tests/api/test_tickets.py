"""POST /tickets runs the agent; GET /tickets/{id}/stream streams its steps as SSE."""

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.events import Event, RunEventBus
from app.agents.graph import NEEDS_HUMAN_REPLY
from app.agents.mcp_client import McpConfigError, ToolClient, ToolResult
from app.agents.replies import refund_reply
from app.models.support import AgentRun, Ticket
from tests.agents.fakes import (
    FakeLLM,
    FakeTools,
    RefundTools,
    customer,
    propose_refund_step,
    reply_step,
    review_step,
    tool_step,
    triage_step,
)
from tests.api.conftest import fake_tools_factory, make_runner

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
    llm = FakeLLM(
        [
            triage_step(),
            tool_step("get_orders", limit=2),
            reply_step("Your order is on its way."),
            review_step(),
        ]
    )
    client = api(make_runner(sessionmaker, llm))

    response = await client.post("/tickets", json=NEW_TICKET)

    assert response.status_code == 202
    ticket, run = await _load(sessionmaker, response.json()["ticket_id"])
    assert ticket.status == "in_progress"
    assert [s["type"] for s in run.steps] == [
        "triage",
        "thought",
        "tool_call",
        "tool_result",
        "thought",
        "review",
        "reply",
    ]
    assert run.steps[2]["args"]["customer_id"] == str(ticket.customer_id)
    assert run.graph_state["outcome"] == "replied"
    assert run.graph_state["draft_reply"] == "Your order is on its way."
    assert (run.tokens_in, run.tokens_out) == (40, 20)
    assert run.latency_ms >= 0


async def test_triage_category_and_priority_are_saved_on_ticket(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLM(
        [triage_step("delivery_issue", "high"), reply_step("It is on its way."), review_step()]
    )
    client = api(make_runner(sessionmaker, llm))

    response = await client.post("/tickets", json=NEW_TICKET)

    ticket, run = await _load(sessionmaker, response.json()["ticket_id"])
    assert (ticket.category, ticket.priority) == ("delivery_issue", "high")
    assert run.graph_state["triage"] == {
        "category": "delivery_issue",
        "priority": "high",
        "needs_action": False,
        "fallback": False,
    }


async def test_failed_triage_saves_escalation_and_escalates_ticket(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    client = api(make_runner(sessionmaker, FakeLLM(["bad", "bad again"])))

    response = await client.post("/tickets", json=NEW_TICKET)

    ticket, run = await _load(sessionmaker, response.json()["ticket_id"])
    assert (ticket.category, ticket.priority) == ("escalation", "medium")
    assert ticket.status == "escalated"
    assert run.graph_state["reason"] == "triage_failed"


async def test_ticket_ids_are_random_uuids(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLM(
        [
            triage_step(),
            reply_step("One."),
            review_step(),
            triage_step(),
            reply_step("Two."),
            review_step(),
        ]
    )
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
    llm = FakeLLM(
        [triage_step(), tool_step("get_customer"), reply_step("All good."), review_step()]
    )
    client = api(make_runner(sessionmaker, llm))
    ticket_id = (await client.post("/tickets", json=NEW_TICKET)).json()["ticket_id"]

    response = await client.get(f"/tickets/{ticket_id}/stream")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(response.text)
    assert [e["type"] for e in events] == [
        "triage",
        "thought",
        "tool_call",
        "tool_result",
        "thought",
        "review",
        "reply",
        "done",
    ]
    assert events[-1]["outcome"] == "replied"
    assert events[-1]["draft_reply"] == "All good."


async def test_stream_follows_a_live_run(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    subscribed = asyncio.Event()

    class WatchedBus(RunEventBus):
        def subscribe(self, ticket_id: uuid.UUID) -> AsyncIterator[Event] | None:
            subscribed.set()
            return super().subscribe(ticket_id)

    bus = WatchedBus()
    client = api(make_runner(sessionmaker, FakeLLM([]), bus=bus))
    async with sessionmaker() as session:
        ticket_id = (await session.scalars(select(Ticket.id).limit(1))).one()
    bus.open(ticket_id)
    await bus.publish(ticket_id, {"type": "thought", "text": "a"})

    request = asyncio.create_task(client.get(f"/tickets/{ticket_id}/stream"))
    await asyncio.wait_for(subscribed.wait(), timeout=5)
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


class _RunRowCheckingTools(RefundTools):
    """Records whether the agent_runs row named in an issue_refund call already exists."""

    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._sessionmaker = sessionmaker
        self.run_row_existed: list[bool] = []

    async def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        if name == "issue_refund":
            async with self._sessionmaker() as session:
                run = await session.get(AgentRun, uuid.UUID(args["run_id"]))
            self.run_row_existed.append(run is not None)
        return await super().call(name, args)


@pytest.mark.usefixtures("seen_ids_rule_off")
async def test_agent_run_row_exists_before_any_write_action(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    payment_id = str(uuid.uuid4())
    llm = FakeLLM([triage_step(), propose_refund_step(payment_id, 500), review_step()])
    tools = _RunRowCheckingTools(sessionmaker)
    client = api(make_runner(sessionmaker, llm, tools_factory=fake_tools_factory(tools)))

    response = await client.post("/tickets", json=NEW_TICKET)

    ticket, run = await _load(sessionmaker, response.json()["ticket_id"])
    assert tools.run_row_existed == [True, True]
    issue_calls = [args for name, args in tools.calls if name == "issue_refund"]
    assert {c["run_id"] for c in issue_calls} == {str(run.id)}
    assert run.graph_state["outcome"] == "action_executed"
    assert run.graph_state["draft_reply"] == refund_reply(500, fully_refunded=True)
    assert ticket.status == "resolved" and ticket.resolved_at is not None


@pytest.mark.usefixtures("seen_ids_rule_off")
async def test_refund_needing_approval_sets_ticket_awaiting_approval(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(str(uuid.uuid4()), 500), review_step()])
    tools = RefundTools(profile=customer(plan="free", refunds_last_30_days=2))  # score 40
    client = api(make_runner(sessionmaker, llm, tools_factory=fake_tools_factory(tools)))

    response = await client.post("/tickets", json=NEW_TICKET)

    ticket, run = await _load(sessionmaker, response.json()["ticket_id"])
    assert ticket.status == "awaiting_approval" and ticket.resolved_at is None
    assert run.graph_state["outcome"] == "awaiting_approval"
    assert run.graph_state["reason"] == "risk_needs_approval"
    assert [a["dry_run"] for n, a in tools.calls if n == "issue_refund"] == [True]


@pytest.mark.usefixtures("seen_ids_rule_off")
async def test_blocked_refund_escalates_ticket(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(str(uuid.uuid4()), 500), review_step()])
    tools = RefundTools(
        profile=customer(plan="free", refunds_last_30_days=5, lifetime_value_paise=0)
    )
    client = api(make_runner(sessionmaker, llm, tools_factory=fake_tools_factory(tools)))

    response = await client.post("/tickets", json=NEW_TICKET)

    ticket, run = await _load(sessionmaker, response.json()["ticket_id"])
    assert ticket.status == "escalated"
    assert run.graph_state["reason"] == "risk_blocked"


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


PRIVATE_MARKER = "victim-secret@example.com"


async def test_stream_never_sends_raw_tool_data(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    data = {"email": PRIVATE_MARKER, "orders": [{"id": 1}, {"id": 2}]}
    tools = FakeTools({"get_orders": ToolResult(ok=True, data=data)})
    llm = FakeLLM([triage_step(), tool_step("get_orders"), reply_step("Checked."), review_step()])
    client = api(make_runner(sessionmaker, llm, tools_factory=fake_tools_factory(tools)))
    ticket_id = (await client.post("/tickets", json=NEW_TICKET)).json()["ticket_id"]

    response = await client.get(f"/tickets/{ticket_id}/stream")

    assert PRIVATE_MARKER not in response.text
    events = _sse_events(response.text)
    call = next(e for e in events if e["type"] == "tool_call")
    result = next(e for e in events if e["type"] == "tool_result")
    assert "customer_id" not in call["args"]
    assert result == {
        "step": 1,
        "type": "tool_result",
        "tool": "get_orders",
        "ok": True,
        "counts": {"orders": 2},
    }
    # The full result is kept in agent_runs for reviewers.
    _, run = await _load(sessionmaker, ticket_id)
    assert run.steps[3]["data"]["email"] == PRIVATE_MARKER


async def test_live_stream_redacts_tool_data_and_errors(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    bus = RunEventBus()
    client = api(make_runner(sessionmaker, FakeLLM([]), bus=bus))
    async with sessionmaker() as session:
        ticket_id = (await session.scalars(select(Ticket.id).limit(1))).one()
    bus.open(ticket_id)
    await bus.publish(
        ticket_id,
        {"type": "tool_result", "tool": "get_customer", "ok": True, "data": PRIVATE_MARKER},
    )

    request = asyncio.create_task(client.get(f"/tickets/{ticket_id}/stream"))
    await asyncio.sleep(0.05)
    await bus.publish(
        ticket_id,
        {"type": "tool_result", "tool": "get_shipment", "ok": False, "error": PRIVATE_MARKER},
    )
    await bus.close(ticket_id)
    response = await request

    assert PRIVATE_MARKER not in response.text
    assert [e["ok"] for e in _sse_events(response.text)] == [True, False]


async def test_crash_log_has_no_ticket_data(
    sessionmaker: async_sessionmaker[AsyncSession], caplog: pytest.LogCaptureFixture
) -> None:
    async with sessionmaker() as session:
        ticket_id = (await session.scalars(select(Ticket.id).limit(1))).one()
    runner = make_runner(sessionmaker, FakeLLM([RuntimeError(f"bad input {PRIVATE_MARKER}")]))

    with caplog.at_level(logging.INFO, logger="ticketpilot.agent"):
        await runner.run(ticket_id)

    assert "agent_run_crashed" in caplog.text
    assert "RuntimeError" in caplog.text
    assert PRIVATE_MARKER not in caplog.text


async def test_failed_save_log_has_no_run_data(
    sessionmaker: async_sessionmaker[AsyncSession], caplog: pytest.LogCaptureFixture
) -> None:
    # Unknown ticket: the run crashes, then saving it breaks the foreign key. The DB error
    # text carries the INSERT parameters (draft reply, steps); none of it may be logged.
    runner = make_runner(sessionmaker, FakeLLM([]))

    with caplog.at_level(logging.INFO, logger="ticketpilot.agent"):
        await runner.run(uuid.uuid4())

    assert "agent_run_save_failed" in caplog.text
    assert NEEDS_HUMAN_REPLY not in caplog.text
    assert "needs_human" not in caplog.text


@pytest.mark.usefixtures("seen_ids_rule_off")
async def test_replay_leaves_out_a_reply_that_was_replaced(
    api: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    """After an undo the saved run must not still tell the customer they were refunded."""
    tools = RefundTools()
    llm = FakeLLM([triage_step(), propose_refund_step(str(uuid.uuid4()), 500), review_step()])
    client = api(make_runner(sessionmaker, llm, tools_factory=fake_tools_factory(tools)))
    ticket_id = (await client.post("/tickets", json=NEW_TICKET)).json()["ticket_id"]
    before = await client.get(f"/tickets/{ticket_id}/stream")
    _, run = await _load(sessionmaker, ticket_id)
    async with sessionmaker() as session:
        saved = await session.get_one(AgentRun, run.id)
        saved.graph_state = {**saved.graph_state, "draft_reply": NEEDS_HUMAN_REPLY}
        await session.commit()

    after = await client.get(f"/tickets/{ticket_id}/stream")

    assert "We have refunded" in json.dumps(_sse_events(before.text), ensure_ascii=False)
    assert "We have refunded" not in json.dumps(_sse_events(after.text), ensure_ascii=False)
    assert _sse_events(after.text)[-1]["draft_reply"] == NEEDS_HUMAN_REPLY
