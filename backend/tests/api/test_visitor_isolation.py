"""A visitor sees and changes only their own copy. Someone else's id looks like no id at all."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import Response
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import AsyncAdaptedQueuePool

from app.agents.approvals import ApprovalService
from app.agents.events import RunEventBus
from app.agents.mcp_client import ToolClient
from app.api.admin_actions import get_approval_service
from app.core.config import Settings
from app.core.db import get_session
from app.main import app
from app.models.business import Customer
from app.models.demo import DemoSession
from app.models.support import Action, AgentRun, Approval, Ticket
from seed.data import DEMO_CUSTOMERS
from tests.agents.fakes import FakeLLM
from tests.api.conftest import DemoClient, NewVisitor, add_action, add_ticket, make_runner

Sessions = async_sessionmaker[AsyncSession]
CUSTOMER = "duplicate_charge"
SEEDED_CUSTOMER = DEMO_CUSTOMERS[0].id


@asynccontextmanager
async def _no_mcp() -> AsyncIterator[ToolClient]:
    raise AssertionError("the MCP server must not be called")
    yield  # pragma: no cover


@pytest.fixture
async def visitors(api: NewVisitor, sessionmaker: Sessions) -> tuple[DemoClient, DemoClient]:
    pair = await api(), await api()
    settings = Settings(database_url="postgresql+asyncpg://unused/unused")
    app.dependency_overrides[get_approval_service] = lambda: ApprovalService(
        sessionmaker=sessionmaker, tools_factory=_no_mcp, settings=settings
    )
    return pair


async def _use_id(client: DemoClient, what: str, some_id: uuid.UUID) -> Response:
    """Every request that names a ticket, an action or a customer."""
    match what:
        case "read" | "stream":
            return await client.get(f"/tickets/{some_id}" + ("/stream" if what == "stream" else ""))
        case "create":
            return await client.new_ticket(customer_id=str(some_id))
        case _:
            return await client.post(f"/demo/actions/{some_id}/{what}", json={})


async def _state(sessionmaker: Sessions, action_id: uuid.UUID) -> tuple[Any, ...]:
    async with sessionmaker() as session:
        action = await session.get_one(Action, action_id)
        approvals = await session.scalar(
            select(func.count(Approval.id)).where(Approval.action_id == action_id)
        )
        tickets = await session.scalar(select(func.count(Ticket.id)))
        return action.status, action.undone_at, approvals, tickets


@pytest.mark.parametrize("what", ["read", "stream", "create", "approve", "reject", "undo"])
@pytest.mark.parametrize("owner", ["other visitor", "seeded customer"])
async def test_someone_elses_id_is_the_same_404_as_an_unknown_one(
    visitors: tuple[DemoClient, DemoClient], sessionmaker: Sessions, what: str, owner: str
) -> None:
    a, b = visitors
    customer_id = b.customers[CUSTOMER] if owner == "other visitor" else SEEDED_CUSTOMER
    status = "executed" if what == "undo" else "pending_approval"
    ticket_id, action_id = await add_action(sessionmaker, customer_id, status)
    ids = {"read": ticket_id, "stream": ticket_id, "create": customer_id}
    before = await _state(sessionmaker, action_id)

    foreign = await _use_id(a, what, ids.get(what, action_id))
    unknown = await _use_id(a, what, uuid.uuid4())

    assert foreign.status_code == unknown.status_code == 404
    assert foreign.json() == unknown.json()
    assert foreign.headers == unknown.headers
    assert await _state(sessionmaker, action_id) == before


async def test_lists_hold_only_the_visitors_own_rows(
    visitors: tuple[DemoClient, DemoClient], sessionmaker: Sessions
) -> None:
    a, b = visitors
    await add_action(sessionmaker, SEEDED_CUSTOMER)
    mine = {c: await add_action(sessionmaker, c.customers[CUSTOMER]) for c in (a, b)}

    for client, (ticket_id, action_id) in mine.items():
        tickets = (await client.get("/tickets")).json()["items"]
        pending = (await client.get("/demo/actions/pending")).json()["items"]
        assert [t["ticket_id"] for t in tickets] == [str(ticket_id)]
        assert [p["action_id"] for p in pending] == [str(action_id)]


async def test_a_visitor_can_reject_their_own_action(
    visitors: tuple[DemoClient, DemoClient], sessionmaker: Sessions
) -> None:
    a, _ = visitors
    ticket_id, action_id = await add_action(sessionmaker, a.customers[CUSTOMER])

    response = await _use_id(a, "reject", action_id)

    assert response.status_code == 200
    async with sessionmaker() as session:
        approval = (
            await session.scalars(select(Approval).where(Approval.action_id == action_id))
        ).one()
        assert (approval.reviewer, approval.decision) == ("demo visitor", "rejected")
        assert (await session.get_one(Ticket, ticket_id)).status == "escalated"


async def test_a_visitor_cannot_choose_the_reviewer_name(
    visitors: tuple[DemoClient, DemoClient],
) -> None:
    response = await visitors[0].post(
        f"/demo/actions/{uuid.uuid4()}/reject", json={"reviewer": "The boss"}
    )

    assert response.status_code == 422


REQUESTS = [
    ("GET", "/tickets"),
    ("POST", "/tickets"),
    ("GET", "/tickets/{id}"),
    ("GET", "/tickets/{id}/stream"),
    ("GET", "/demo/actions/pending"),
    ("POST", "/demo/actions/{id}/approve"),
    ("POST", "/demo/actions/{id}/reject"),
    ("POST", "/demo/actions/{id}/undo"),
]


@pytest.mark.parametrize(("method", "path"), REQUESTS)
async def test_missing_wrong_and_expired_sessions_get_the_same_401(
    visitors: tuple[DemoClient, DemoClient], sessionmaker: Sessions, method: str, path: str
) -> None:
    client, _ = visitors
    ticket_id, action_id = await add_action(sessionmaker, client.customers[CUSTOMER])
    url = path.format(id=action_id if "actions" in path else ticket_id)
    body = {"customer_id": str(client.customers[CUSTOMER]), "subject": "s", "body": "b"}
    json = {"json": body if path == "/tickets" else {}} if method == "POST" else {}
    async with sessionmaker() as session:
        session_id = await session.scalar(
            select(Customer.demo_session_id).where(Customer.id == client.customers[CUSTOMER])
        )
        await session.execute(
            update(DemoSession)
            .where(DemoSession.id == session_id)
            .values(expires_at=datetime.now(UTC) - timedelta(seconds=1))
        )
        await session.commit()
    before = await _state(sessionmaker, action_id)

    expired = await client.request(method, url, **json)
    client.cookies.clear()
    missing = await client.request(method, url, **json)
    client.cookies.set("demo_session", "x" * 43)
    wrong = await client.request(method, url, **json)

    assert {r.status_code for r in (expired, missing, wrong)} == {401}
    assert expired.json() == missing.json() == wrong.json()
    assert await _state(sessionmaker, action_id) == before


async def test_a_session_does_not_open_the_admin_routes(
    visitors: tuple[DemoClient, DemoClient],
) -> None:
    assert (await visitors[0].get("/admin/actions/pending")).status_code == 401


# --- what a ticket shows ---------------------------------------------------------------------


async def test_ticket_details_are_a_fixed_list_of_fields(
    visitors: tuple[DemoClient, DemoClient], sessionmaker: Sessions
) -> None:
    client, _ = visitors
    ticket_id, action_id = await add_action(
        sessionmaker,
        client.customers[CUSTOMER],
        graph_state={
            "outcome": "awaiting_approval",
            "reason": "SECRET reason",
            "draft_reply": "We are looking into it.",
            "triage": {"category": "SECRET triage"},
        },
        steps=[
            {"type": "thought", "text": "SECRET thought"},
            {"type": "review", "reply": "SECRET sent back", "feedback": "SECRET feedback"},
        ],
        trace_id="SECRET-trace",
    )

    response = await client.get(f"/tickets/{ticket_id}")

    assert response.status_code == 200
    data = response.json()
    assert set(data) == {
        "ticket_id", "customer_id", "subject", "body", "status", "category", "priority",
        "created_at", "resolved_at", "actions", "reply",
    }  # fmt: skip
    assert data["reply"] == "We are looking into it."
    [action] = data["actions"]
    assert set(action) == {
        "action_id", "tool", "status", "amount_paise", "risk_score", "created_at",
        "executed_at", "undone_at",
    }  # fmt: skip
    assert (action["action_id"], action["amount_paise"]) == (str(action_id), 500)
    for hidden in ("SECRET", "secret-key", "model text", "internal detail"):
        assert hidden not in response.text


async def test_there_is_no_reply_until_the_latest_run_has_an_outcome(
    visitors: tuple[DemoClient, DemoClient], sessionmaker: Sessions
) -> None:
    client, _ = visitors
    ticket_id = await add_ticket(sessionmaker, client.customers[CUSTOMER])

    async def reply() -> str | None:
        shown: str | None = (await client.get(f"/tickets/{ticket_id}")).json()["reply"]
        return shown

    async def add_run(age: timedelta, **graph_state: Any) -> None:
        async with sessionmaker() as session:
            session.add(
                AgentRun(
                    ticket_id=ticket_id,
                    created_at=datetime.now(UTC) - age,
                    graph_state=graph_state,
                    steps=[],
                    tokens_in=0,
                    tokens_out=0,
                    cost_micro_usd=0,
                    latency_ms=0,
                )
            )
            await session.commit()

    assert await reply() is None
    await add_run(timedelta(minutes=2), outcome="replied", draft_reply="First.")
    assert await reply() == "First."
    await add_run(timedelta(minutes=1), outcome=None, draft_reply="Not final")
    assert await reply() is None


async def test_ticket_list_is_newest_first_and_limited(
    visitors: tuple[DemoClient, DemoClient], sessionmaker: Sessions
) -> None:
    client, _ = visitors
    ids = [await add_ticket(sessionmaker, client.customers[CUSTOMER]) for _ in range(3)]

    items = (await client.get("/tickets", params={"limit": 2})).json()["items"]

    assert [t["ticket_id"] for t in items] == [str(ids[2]), str(ids[1])]
    assert set(items[0]) == {
        "ticket_id", "customer_id", "subject", "status", "category", "priority",
        "created_at", "resolved_at",
    }  # fmt: skip


async def test_a_replayed_stream_ends_with_the_fields_of_a_live_one(
    visitors: tuple[DemoClient, DemoClient], sessionmaker: Sessions
) -> None:
    client, _ = visitors
    ticket_id, _ = await add_action(
        sessionmaker,
        client.customers[CUSTOMER],
        graph_state={
            "outcome": "replied", "reason": None, "draft_reply": "Hi",
            "llm_calls": 3, "triage": {"internal": "SECRET"},
        },
    )  # fmt: skip

    response = await client.get(f"/tickets/{ticket_id}/stream")

    done = json.loads(response.text.strip().split("data: ")[-1])
    assert set(done) == {"type", "run_id", "outcome", "reason", "draft_reply"}
    assert (done["outcome"], done["draft_reply"]) == ("replied", "Hi")


@pytest.mark.parametrize(
    "event_type",
    [
        "tool_result", "tool_rejected", "proposal_rejected", "action_proposed", "action_dry_run",
        "action_executed", "action_failed", "risk_scored", "a type added later",
    ],
)  # fmt: skip
async def test_no_streamed_event_shows_errors_tool_data_or_idempotency_keys(
    visitors: tuple[DemoClient, DemoClient], sessionmaker: Sessions, event_type: str
) -> None:
    client, _ = visitors
    hidden = {"error": "SECRET", "data": {"x": "SECRET"}, "idempotency_key": "SECRET"}
    ticket_id, _ = await add_action(
        sessionmaker,
        client.customers[CUSTOMER],
        steps=[{"step": 1, "type": event_type, "tool": "issue_refund", **hidden}],
    )

    response = await client.get(f"/tickets/{ticket_id}/stream")

    assert f"event: {event_type}" in response.text  # the step itself is still shown
    assert "SECRET" not in response.text
    assert not any(f'"{name}"' in response.text for name in hidden)


# --- database connections --------------------------------------------------------------------


@pytest.fixture
async def one_connection(api_db_url: str) -> AsyncIterator[Sessions]:
    """A database pool that has a single connection to give."""
    engine = create_async_engine(api_db_url, pool_size=1, max_overflow=0, pool_timeout=1)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


def _use_for_requests(sessions: Sessions) -> None:
    async def session() -> AsyncIterator[AsyncSession]:
        async with sessions() as opened:
            yield opened

    app.dependency_overrides[get_session] = session


async def test_the_session_check_holds_no_connection_during_a_decision(
    visitors: tuple[DemoClient, DemoClient], sessionmaker: Sessions, one_connection: Sessions
) -> None:
    """Otherwise as many decisions at once as the pool is large wait for each other."""
    client, _ = visitors
    _, action_id = await add_action(sessionmaker, client.customers[CUSTOMER])
    _use_for_requests(one_connection)
    app.dependency_overrides[get_approval_service] = lambda: ApprovalService(
        sessionmaker=one_connection,
        tools_factory=_no_mcp,
        settings=Settings(database_url="postgresql+asyncpg://unused/unused"),
    )

    assert (await _use_id(client, "reject", action_id)).status_code == 200


async def test_an_open_stream_holds_no_connection(
    api: NewVisitor, sessionmaker: Sessions, one_connection: Sessions
) -> None:
    bus, following = RunEventBus(), asyncio.Event()

    client = await api(make_runner(sessionmaker, FakeLLM([]), bus=bus))
    ticket_id = await add_ticket(sessionmaker, client.customers[CUSTOMER])
    _use_for_requests(one_connection)
    real = bus.subscribe

    def subscribe(some_id: uuid.UUID) -> Any:
        events = real(some_id)
        assert events is not None

        async def follow() -> AsyncIterator[dict[str, Any]]:
            following.set()
            async for event in events:
                yield event

        return follow()

    bus.subscribe = subscribe  # type: ignore[method-assign]
    bus.open(ticket_id)
    request = asyncio.create_task(client.get(f"/tickets/{ticket_id}/stream"))
    async with asyncio.timeout(5):
        await following.wait()

    pool = one_connection.kw["bind"].pool
    assert isinstance(pool, AsyncAdaptedQueuePool)
    held = pool.checkedout()
    await bus.close(ticket_id)
    assert (await request).status_code == 200
    assert held == 0
