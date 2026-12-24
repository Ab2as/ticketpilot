"""The admin API against the real MCP server: approve, reject, edit and undo a held refund."""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import httpx2
import pytest
from pydantic import SecretStr
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from starlette.types import ASGIApp
from test_refunds import (
    PaymentCase,
    _actions_for,
    _fresh_case,
    _params,
    _payment,
    _record_risk,
    _refund,
)
from test_reships import OrderCase, _call, _order, _score, _set_shipment, _shipments

from app.agents.approvals import ApprovalService
from app.agents.mcp_client import McpToolClient, ToolClient, ToolResult, ToolUnavailableError
from app.agents.replies import NEEDS_HUMAN_REPLY, refund_reply, reship_reply
from app.api.admin_actions import get_approval_service
from app.core.config import Settings
from app.main import app as api_app
from app.models.business import Customer, Payment
from app.models.support import Action, AgentRun, Approval, Ticket
from seed.data import ANCHOR
from tests.db import migrate, seed, temporary_database
from ticketpilot_mcp import reships

pytestmark = pytest.mark.anyio

Sessions = async_sessionmaker[AsyncSession]
ADMIN_TOKEN = "a" * 32


@pytest.fixture(scope="module")
def seeded_db_url() -> Iterator[str]:
    """Overrides the shared read-only database: these tests write."""
    with temporary_database() as url:
        migrate(url)
        seed(url)
        yield url


@pytest.fixture
async def owner(seeded_db_url: str) -> AsyncIterator[Sessions]:
    engine = create_async_engine(seeded_db_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
def writer(write_engine: AsyncEngine) -> Sessions:
    return async_sessionmaker(write_engine)


class Mcp:
    """Makes MCP sessions. down: unreachable. broken: every call is a tool error.
    lose_reply: the call runs, its answer is lost. close_fails: closing the session raises."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self._app, self._token = app, token
        self.down = self.lose_reply = self.broken = self.close_fails = False
        self.sessions = 0

    def __call__(self) -> AbstractAsyncContextManager[ToolClient]:
        self.sessions += 1
        if self.down:
            raise ToolUnavailableError("down")
        client = McpToolClient(
            "http://127.0.0.1:8001/mcp",
            SecretStr(self._token),
            timeout_seconds=10,
            transport=httpx2.ASGITransport(app=self._app),
        )
        if self.broken:

            async def fail(name: str, args: dict[str, Any]) -> ToolResult:
                return ToolResult(ok=False, error="secret detail")

            client.call = fail  # type: ignore[method-assign]
        if self.lose_reply:
            real = client.call

            async def call(name: str, args: dict[str, Any]) -> Any:
                await real(name, args)
                raise ToolUnavailableError("answer lost")

            client.call = call  # type: ignore[method-assign]
        return _close_fails(client) if self.close_fails else client


@asynccontextmanager
async def _close_fails(client: McpToolClient) -> AsyncIterator[ToolClient]:
    async with client as tools:
        yield tools
    raise ExceptionGroup("session close", [OSError("connection reset")])


@pytest.fixture
def mcp(mcp_app: ASGIApp, auth_token: str) -> Mcp:
    return Mcp(mcp_app, auth_token)


@pytest.fixture
async def admin(owner: Sessions, mcp: Mcp) -> AsyncIterator[httpx.AsyncClient]:
    settings = Settings(
        database_url="postgresql+asyncpg://unused/unused", agent_retry_backoff_seconds=0
    )
    service = ApprovalService(sessionmaker=owner, tools_factory=mcp, settings=settings)
    api_app.dependency_overrides[get_approval_service] = lambda: service
    api_app.state.admin_api_token = SecretStr(ADMIN_TOKEN)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api_app),
        base_url="http://test",
        headers={"Authorization": f"Bearer {ADMIN_TOKEN}"},
    ) as client:
        yield client
    api_app.dependency_overrides.clear()
    del api_app.state.admin_api_token


@dataclass(frozen=True)
class Held:
    case: PaymentCase
    action_id: uuid.UUID
    ticket_id: uuid.UUID


async def _held(
    owner: Sessions, writer: Sessions, amount: int = 500, route: str = "approval", score: int = 40
) -> Held:
    """A scored refund whose agent run has ended, on its own ticket."""
    case = await _fresh_case(owner)
    async with owner() as session:
        ticket = Ticket(
            customer_id=case.customer_id, subject="s", body="b", status="awaiting_approval"
        )
        session.add(ticket)
        await session.flush()
        await session.execute(
            update(AgentRun)
            .where(AgentRun.id == case.run_id)
            .values(ticket_id=ticket.id, graph_state={"outcome": "awaiting_approval"})
        )
        await session.commit()
    params = _params(case, amount_paise=amount)
    assert (await _refund(writer, params)).ok
    await _record_risk(writer, params, route=route, score=score)
    [action] = await _actions_for(owner, f"{case.run_id}:0")
    return Held(case, action.id, ticket.id)


@pytest.fixture
async def held(owner: Sessions, writer: Sessions) -> Held:
    return await _held(owner, writer)


@dataclass(frozen=True)
class Stored:
    action: Action
    approval: Approval | None
    ticket: Ticket
    run: AgentRun
    payment: Payment


async def _stored(owner: Sessions, held: Held) -> Stored:
    async with owner() as session:
        return Stored(
            action=await session.get_one(Action, held.action_id),
            approval=await session.scalar(
                select(Approval).where(Approval.action_id == held.action_id)
            ),
            ticket=await session.get_one(Ticket, held.ticket_id),
            run=await session.get_one(AgentRun, held.case.run_id),
            payment=await _payment(owner, held.case.payment_id),
        )


async def _post(admin: httpx.AsyncClient, held: Held, verb: str, **body: Any) -> httpx.Response:
    return await admin.post(
        f"/admin/actions/{held.action_id}/{verb}", json={"reviewer": "asha", **body}
    )


# --- list ------------------------------------------------------------------------------------


async def test_pending_lists_held_actions_of_finished_runs(
    admin: httpx.AsyncClient, owner: Sessions, writer: Sessions, held: Held
) -> None:
    running, blocked = (
        await _held(owner, writer),
        await _held(owner, writer, route="blocked", score=80),
    )
    async with owner() as session:
        await session.execute(
            update(AgentRun)
            .where(AgentRun.id == running.case.run_id)
            .values(graph_state={"outcome": None})
        )
        await session.commit()

    response = await admin.get("/admin/actions/pending", params={"limit": 100})

    items = {i["action_id"]: i for i in response.json()["items"]}
    assert str(running.action_id) not in items and str(blocked.action_id) not in items
    item = items[str(held.action_id)]
    assert item["ticket_id"] == str(held.ticket_id)
    assert (item["status"], item["risk_score"]) == ("pending_approval", 40)
    assert item["params"]["amount_paise"] == 500
    assert item["risk_breakdown"]["route"] == "approval"
    # Too early to decide: the run would overwrite the ticket's status.
    assert (await _post(admin, running, "approve")).status_code == 409


# --- approve ---------------------------------------------------------------------------------


async def test_approve_executes_and_resolves_the_ticket(
    admin: httpx.AsyncClient, owner: Sessions, held: Held
) -> None:
    response = await _post(admin, held, "approve", note="ok")

    body, stored = response.json(), await _stored(owner, held)
    assert response.status_code == 200, body
    fully = held.case.amount_paise == 500
    assert body["status"] == "executed" and body["amount_paise"] == 500
    assert body["customer_reply"] == refund_reply(500, fully)
    assert stored.payment.refunded_amount_paise == 500
    assert stored.action.idempotency_key == f"{held.case.run_id}:0"  # the original key
    assert stored.approval is not None
    assert (stored.approval.reviewer, stored.approval.decision) == ("asha", "approved")
    assert (stored.approval.note, stored.approval.edited_params) == ("ok", None)
    assert stored.ticket.status == "resolved" and stored.ticket.resolved_at is not None
    assert stored.run.graph_state["outcome"] == "action_executed"
    assert stored.run.graph_state["draft_reply"] == body["customer_reply"]


async def test_concurrent_approves_refund_once(
    admin: httpx.AsyncClient, owner: Sessions, held: Held
) -> None:
    responses = await asyncio.gather(*(_post(admin, held, "approve") for _ in range(4)))

    assert [r.status_code for r in responses] == [200] * 4
    assert (await _stored(owner, held)).payment.refunded_amount_paise == 500


async def test_second_approve_returns_the_result_without_executing(
    admin: httpx.AsyncClient, owner: Sessions, mcp: Mcp, held: Held
) -> None:
    first = await _post(admin, held, "approve")
    sessions = mcp.sessions

    second = await _post(admin, held, "approve")

    assert second.status_code == 200 and second.json() == first.json()
    assert mcp.sessions == sessions
    assert (await _stored(owner, held)).payment.refunded_amount_paise == 500


async def test_approve_racing_reject_has_one_winner(
    admin: httpx.AsyncClient, owner: Sessions, writer: Sessions
) -> None:
    for _ in range(5):
        held = await _held(owner, writer)

        approve, reject = await asyncio.gather(
            _post(admin, held, "approve"), _post(admin, held, "reject")
        )

        assert sorted([approve.status_code, reject.status_code]) == [200, 409]
        stored = await _stored(owner, held)
        assert stored.approval is not None
        if approve.status_code == 200:
            assert stored.approval.decision == "approved"
            assert stored.payment.refunded_amount_paise == 500
            assert stored.ticket.status == "resolved"
        else:
            assert stored.approval.decision == "rejected"
            assert stored.payment.refunded_amount_paise == 0
            assert stored.ticket.status == "escalated"


@pytest.mark.parametrize("first", ["approve", "reject"])
async def test_decision_holds_the_action_row_until_it_commits(
    admin: httpx.AsyncClient, owner: Sessions, held: Held, first: str
) -> None:
    """Deterministic: whoever waits for the row sees the first decision and gets a 409."""
    async with owner() as session:
        await session.scalar(select(Action).where(Action.id == held.action_id).with_for_update())
        winner = asyncio.create_task(_post(admin, held, first))
        await asyncio.sleep(0.2)
        loser = asyncio.create_task(
            _post(admin, held, "reject" if first == "approve" else "approve")
        )
        await asyncio.sleep(0.2)
        assert not winner.done() and not loser.done()
        await session.commit()

    assert ((await winner).status_code, (await loser).status_code) == (200, 409)


async def test_approve_with_a_lower_amount_stores_the_edit_and_rescores(
    admin: httpx.AsyncClient, owner: Sessions, held: Held
) -> None:
    response = await _post(admin, held, "approve", amount_paise=300)

    stored = await _stored(owner, held)
    assert response.status_code == 200 and response.json()["amount_paise"] == 300
    assert "₹3.00" in response.json()["customer_reply"]
    assert stored.payment.refunded_amount_paise == 300
    assert stored.approval is not None
    assert stored.approval.decision == "edited"
    assert stored.approval.edited_params == {"amount_paise": 300}
    assert stored.action.risk_breakdown is not None
    assert stored.action.risk_breakdown["factors"][1]["detail"] == "300 paise"
    # A different decision afterwards is a conflict, the same one is not.
    assert (await _post(admin, held, "approve")).status_code == 409
    assert (await _post(admin, held, "approve", amount_paise=300)).status_code == 200


@pytest.mark.parametrize("amount", [500, 501, 0, -1, "300", 1.5, True])
async def test_edited_amount_must_be_lower(
    admin: httpx.AsyncClient, owner: Sessions, held: Held, amount: Any
) -> None:
    response = await _post(admin, held, "approve", amount_paise=amount)

    stored = await _stored(owner, held)
    assert response.status_code == 422
    assert stored.approval is None and stored.action.status == "pending_approval"
    assert stored.payment.refunded_amount_paise == 0


@pytest.mark.parametrize("route", ["blocked", "approval"])
async def test_action_scored_above_70_cannot_be_approved(
    admin: httpx.AsyncClient, owner: Sessions, writer: Sessions, mcp: Mcp, route: str
) -> None:
    held = await _held(owner, writer, route=route, score=71)

    response = await _post(admin, held, "approve")

    stored = await _stored(owner, held)
    assert response.status_code == 409
    assert stored.approval is None and mcp.sessions == 0
    assert stored.payment.refunded_amount_paise == 0


async def test_rescore_above_70_escalates_instead_of_refunding(
    admin: httpx.AsyncClient, owner: Sessions, writer: Sessions
) -> None:
    held = await _held(owner, writer)
    async with owner() as session:  # the customer's facts change while the refund waits
        await session.execute(
            update(Customer)
            .where(Customer.id == held.case.customer_id)
            .values(plan="free", lifetime_value_paise=0)
        )
        await session.execute(
            update(Payment)
            .where(Payment.id == held.case.payment_id)
            .values(refunded_amount_paise=100, refunded_at=ANCHOR, status="partially_refunded")
        )
        # and five other payments of the same customer were refunded recently.
        order_id = await session.scalar(
            select(Payment.order_id).where(Payment.id == held.case.payment_id)
        )
        for i in range(5):
            session.add(
                Payment(
                    order_id=order_id,
                    amount_paise=1000,
                    status="refunded",
                    gateway_ref=f"test-{held.action_id}-{i}",
                    refunded_amount_paise=1000,
                    refunded_at=ANCHOR,
                )
            )
        await session.commit()

    response = await _post(admin, held, "approve")

    stored = await _stored(owner, held)
    assert response.status_code == 409
    assert stored.action.status == "blocked" and (stored.action.risk_score or 0) > 70
    assert stored.payment.refunded_amount_paise == 100
    assert stored.ticket.status == "escalated"
    assert stored.run.graph_state["draft_reply"] == NEEDS_HUMAN_REPLY
    assert (await _post(admin, held, "approve")).status_code == 409


async def test_approve_while_mcp_is_down_can_be_resumed(
    admin: httpx.AsyncClient, owner: Sessions, mcp: Mcp, held: Held
) -> None:
    mcp.down = True
    down = await _post(admin, held, "approve")
    waiting = await _stored(owner, held)
    pending = (await admin.get("/admin/actions/pending", params={"limit": 100})).json()["items"]
    mcp.down = False
    resumed = await _post(admin, held, "approve")

    assert down.status_code == 503
    assert waiting.action.status == "approved" and waiting.payment.refunded_amount_paise == 0
    assert waiting.ticket.status == "awaiting_approval"
    assert [i["status"] for i in pending if i["action_id"] == str(held.action_id)] == ["approved"]
    assert resumed.status_code == 200
    assert (await _stored(owner, held)).payment.refunded_amount_paise == 500


async def test_error_while_closing_the_session_still_settles_the_ticket(
    admin: httpx.AsyncClient, owner: Sessions, mcp: Mcp, held: Held
) -> None:
    mcp.close_fails = True

    response = await _post(admin, held, "approve")

    stored = await _stored(owner, held)
    assert response.status_code == 200
    assert stored.payment.refunded_amount_paise == 500 and stored.ticket.status == "resolved"


async def test_lost_answer_after_execution_is_reported_as_executed(
    admin: httpx.AsyncClient, owner: Sessions, mcp: Mcp, held: Held
) -> None:
    mcp.lose_reply = True

    response = await _post(admin, held, "approve")

    assert response.status_code == 200 and response.json()["status"] == "executed"
    assert (await _stored(owner, held)).payment.refunded_amount_paise == 500


# --- reject ----------------------------------------------------------------------------------


async def test_reject_executes_nothing_and_escalates(
    admin: httpx.AsyncClient, owner: Sessions, mcp: Mcp, held: Held
) -> None:
    response = await _post(admin, held, "reject", note="not owed")

    stored = await _stored(owner, held)
    assert response.status_code == 200 and response.json()["status"] == "rejected"
    assert mcp.sessions == 0 and stored.payment.refunded_amount_paise == 0
    assert stored.action.status == "rejected" and stored.action.executed_at is None
    assert stored.approval is not None and stored.approval.decision == "rejected"
    assert stored.ticket.status == "escalated"
    assert (await _post(admin, held, "approve")).status_code == 409
    assert (await _stored(owner, held)).payment.refunded_amount_paise == 0


# --- undo ------------------------------------------------------------------------------------


async def test_undo_restores_the_payment_and_hands_the_ticket_over(
    admin: httpx.AsyncClient, owner: Sessions, held: Held
) -> None:
    before = (await _stored(owner, held)).payment
    await _post(admin, held, "approve")

    first = await _post(admin, held, "undo")
    second = await _post(admin, held, "undo")

    stored = await _stored(owner, held)
    assert first.status_code == 200 and first.json()["status"] == "undone"
    assert second.status_code == 200 and second.json() == first.json()
    for column in ("refunded_amount_paise", "refunded_at", "status"):
        assert getattr(stored.payment, column) == getattr(before, column)
    assert stored.action.undone_at == ANCHOR
    assert stored.ticket.status == "escalated" and stored.ticket.resolved_at is None
    # The saved draft must not keep telling the customer that they were refunded.
    assert stored.run.graph_state["draft_reply"] == NEEDS_HUMAN_REPLY
    [audit] = await _actions_for(owner, f"undo:{held.action_id}")
    assert audit.params["requested_by_unverified"] == "asha"
    assert (await _post(admin, held, "approve")).status_code == 409


async def test_undo_is_refused_when_the_payment_changed(
    admin: httpx.AsyncClient, owner: Sessions, held: Held
) -> None:
    await _post(admin, held, "approve")
    async with owner() as session:
        await session.execute(
            update(Payment)
            .where(Payment.id == held.case.payment_id)
            .values(refunded_amount_paise=501)
        )
        await session.commit()

    response = await _post(admin, held, "undo")

    stored = await _stored(owner, held)
    assert response.status_code == 409
    assert stored.payment.refunded_amount_paise == 501
    assert stored.action.status == "executed" and stored.ticket.status == "resolved"


async def test_undo_before_execution_is_a_conflict(admin: httpx.AsyncClient, held: Held) -> None:
    assert (await _post(admin, held, "undo")).status_code == 409


async def test_undo_while_mcp_is_down_is_503(
    admin: httpx.AsyncClient, owner: Sessions, mcp: Mcp, held: Held
) -> None:
    await _post(admin, held, "approve")
    mcp.down = True

    assert (await _post(admin, held, "undo")).status_code == 503
    assert (await _stored(owner, held)).action.status == "executed"


async def _automatic(owner: Sessions, writer: Sessions) -> Held:
    """A refund that ran on its own, but whose run ended without knowing it did."""
    held = await _held(owner, writer, route="auto", score=10)
    assert (await _refund(writer, _params(held.case, dry_run=False))).ok
    async with owner() as session:
        await session.execute(
            update(AgentRun)
            .where(AgentRun.id == held.case.run_id)
            .values(graph_state={"outcome": "needs_human", "reason": "tool_unavailable"})
        )
        await session.execute(
            update(Ticket).where(Ticket.id == held.ticket_id).values(status="escalated")
        )
        await session.commit()
    return held


@pytest.mark.usefixtures("duplicate_rule_off")
async def test_automatic_refund_can_be_undone(
    admin: httpx.AsyncClient, owner: Sessions, writer: Sessions
) -> None:
    held = await _automatic(owner, writer)

    assert (await _post(admin, held, "undo")).status_code == 200
    assert (await _stored(owner, held)).payment.refunded_amount_paise == 0


@pytest.mark.parametrize("cause", ["down", "changed"])
@pytest.mark.usefixtures("duplicate_rule_off")
async def test_failed_undo_leaves_run_and_ticket_alone(
    admin: httpx.AsyncClient, owner: Sessions, writer: Sessions, mcp: Mcp, cause: str
) -> None:
    held = await _automatic(owner, writer)
    if cause == "down":
        mcp.down = True
    else:
        async with owner() as session:
            await session.execute(
                update(Payment)
                .where(Payment.id == held.case.payment_id)
                .values(refunded_amount_paise=501)
            )
            await session.commit()

    response = await _post(admin, held, "undo")

    stored = await _stored(owner, held)
    assert response.status_code == (503 if cause == "down" else 409)
    assert stored.ticket.status == "escalated" and stored.ticket.resolved_at is None
    assert stored.run.graph_state == {"outcome": "needs_human", "reason": "tool_unavailable"}


# --- recovery --------------------------------------------------------------------------------


async def _listed(admin: httpx.AsyncClient, held: Held) -> list[str]:
    items = (await admin.get("/admin/actions/pending", params={"limit": 100})).json()["items"]
    return [i["status"] for i in items if i["action_id"] == str(held.action_id)]


async def test_run_that_was_never_saved_can_still_be_decided(
    admin: httpx.AsyncClient, owner: Sessions, held: Held
) -> None:
    """The API died during the run: after a while the action must not be stuck."""
    async with owner() as session:
        await session.execute(
            update(AgentRun)
            .where(AgentRun.id == held.case.run_id)
            .values(
                graph_state={"outcome": None}, created_at=datetime.now(UTC) - timedelta(hours=2)
            )
        )
        await session.commit()

    assert await _listed(admin, held) == ["pending_approval"]
    assert (await _post(admin, held, "approve")).status_code == 200
    assert (await _stored(owner, held)).ticket.status == "resolved"


@pytest.mark.parametrize("verb", ["approve", "undo"])
async def test_change_whose_ticket_was_not_updated_is_listed_and_repairable(
    admin: httpx.AsyncClient, owner: Sessions, held: Held, verb: str
) -> None:
    """The API died after the MCP server committed, before the ticket was updated."""
    await _post(admin, held, "approve")
    if verb == "undo":
        await _post(admin, held, "undo")
    assert await _listed(admin, held) == []
    async with owner() as session:
        await session.execute(
            update(AgentRun)
            .where(AgentRun.id == held.case.run_id)
            .values(graph_state={"outcome": "awaiting_approval", "reason": "risk_needs_approval"})
        )
        await session.execute(
            update(Ticket).where(Ticket.id == held.ticket_id).values(status="awaiting_approval")
        )
        await session.commit()

    assert await _listed(admin, held) == ["executed" if verb == "approve" else "undone"]
    assert (await _post(admin, held, verb)).status_code == 200

    assert await _listed(admin, held) == []
    stored = await _stored(owner, held)
    assert stored.ticket.status == ("resolved" if verb == "approve" else "escalated")
    assert stored.payment.refunded_amount_paise == (500 if verb == "approve" else 0)


async def test_tool_error_is_logged_and_is_not_called_temporary(
    admin: httpx.AsyncClient, owner: Sessions, mcp: Mcp, held: Held, caplog: Any
) -> None:
    mcp.broken = True

    with caplog.at_level(logging.ERROR, logger="ticketpilot.approvals"):
        response = await _post(admin, held, "approve")

    assert response.status_code == 502
    assert "admin_tool_failed" in caplog.text and "tool_error" in caplog.text
    assert "secret detail" not in caplog.text + response.text
    mcp.broken = False
    assert (await _post(admin, held, "approve")).status_code == 200


# --- input -----------------------------------------------------------------------------------


@pytest.mark.parametrize("verb", ["approve", "reject", "undo"])
async def test_unknown_action_is_404_and_bad_input_422(
    admin: httpx.AsyncClient, held: Held, verb: str
) -> None:
    url = f"/admin/actions/{uuid.uuid4()}/{verb}"
    assert (await admin.post(url, json={"reviewer": "asha"})).status_code == 404
    for body in ({}, {"reviewer": " "}, {"reviewer": "a\x00b"}, {"reviewer": "a", "extra": 1}):
        response = await admin.post(f"/admin/actions/{held.action_id}/{verb}", json=body)
        assert response.status_code == 422, body


async def test_reviewer_is_documented_as_unverified() -> None:
    schemas = api_app.openapi()["components"]["schemas"]

    for name in ("ApproveIn", "RejectIn", "UndoIn"):
        assert "not verified" in schemas[name]["properties"]["reviewer"]["description"].lower()


# --- reships ---------------------------------------------------------------------------------


async def _held_reship(owner: Sessions, writer: Sessions) -> tuple[Held, OrderCase]:
    """A delayed order whose reship waits for a decision, its run ended, on its own ticket."""
    case = await _order(owner, "delayed")
    async with owner() as session:
        run = await session.get_one(AgentRun, case.run_id)
        run.graph_state = {"outcome": "awaiting_approval"}
        ticket_id = run.ticket_id
        await session.commit()
    assert (await _call(writer, case, dry_run=True)).ok
    await _score(writer, case, route="approval")
    [action] = await _actions_for(owner, case.key)
    payment = PaymentCase(case.customer_id, case.payment_id, 1000, case.run_id)
    return Held(payment, action.id, ticket_id), case


async def test_a_held_reship_is_listed_approved_and_undone(
    admin: httpx.AsyncClient, owner: Sessions, writer: Sessions
) -> None:
    held, case = await _held_reship(owner, writer)
    assert await _listed(admin, held) == ["pending_approval"]

    approved = await _post(admin, held, "approve")

    stored = await _stored(owner, held)
    assert approved.status_code == 200 and approved.json()["status"] == "executed"
    assert approved.json()["amount_paise"] == 1000
    assert approved.json()["customer_reply"] == reship_reply()
    assert stored.ticket.status == "resolved"
    assert stored.payment.refunded_amount_paise == 0
    assert len(await _shipments(owner, case)) == 2
    assert await _listed(admin, held) == []

    undone, again = await _post(admin, held, "undo"), await _post(admin, held, "undo")

    stored = await _stored(owner, held)
    assert undone.status_code == again.status_code == 200
    assert undone.json()["status"] == "undone"
    assert stored.ticket.status == "escalated"
    assert stored.run.graph_state["reason"] == "reship_undone"
    assert stored.run.graph_state["draft_reply"] == NEEDS_HUMAN_REPLY
    assert [s.status for s in await _shipments(owner, case)] == ["delayed", "cancelled"]
    assert await _listed(admin, held) == []


async def test_a_reship_that_has_left_cannot_be_undone(
    admin: httpx.AsyncClient, owner: Sessions, writer: Sessions
) -> None:
    held, case = await _held_reship(owner, writer)
    await _post(admin, held, "approve")
    await _set_shipment(owner, case, "in_transit", reship=True)

    response = await _post(admin, held, "undo")

    assert response.status_code == 409
    assert response.json()["detail"] == reships.ALREADY_ON_ITS_WAY
    assert (await _stored(owner, held)).ticket.status == "resolved"


async def test_a_reship_cannot_be_approved_with_an_amount(
    admin: httpx.AsyncClient, owner: Sessions, writer: Sessions
) -> None:
    held, case = await _held_reship(owner, writer)

    response = await _post(admin, held, "approve", amount_paise=1)

    assert response.status_code == 422
    assert "Only a refund" in response.json()["detail"]
    assert (await _stored(owner, held)).action.status == "pending_approval"
    assert len(await _shipments(owner, case)) == 1


async def test_a_rejected_reship_sends_nothing(
    admin: httpx.AsyncClient, owner: Sessions, writer: Sessions
) -> None:
    held, case = await _held_reship(owner, writer)

    response = await _post(admin, held, "reject")

    assert response.status_code == 200
    assert (await _stored(owner, held)).ticket.status == "escalated"
    assert len(await _shipments(owner, case)) == 1


async def test_an_approval_refused_by_the_refund_reship_rule_says_why(
    admin: httpx.AsyncClient, owner: Sessions, writer: Sessions
) -> None:
    """The refund happened while the reship was waiting for a decision."""
    held, case = await _held_reship(owner, writer)
    async with owner() as session:
        await session.execute(
            update(Payment)
            .where(Payment.id == case.payment_id)
            .values(refunded_amount_paise=1000, refunded_at=ANCHOR, status="refunded")
        )
        await session.commit()

    response = await _post(admin, held, "approve")

    stored = await _stored(owner, held)
    assert response.status_code == 409 and reships.ORDER_REFUNDED in response.json()["detail"]
    assert stored.action.status == "failed" and stored.ticket.status == "escalated"
    assert stored.run.graph_state["reason"] == "order_already_refunded"
    assert stored.run.graph_state["draft_reply"] == NEEDS_HUMAN_REPLY  # nothing about eligibility
    assert len(await _shipments(owner, case)) == 1
    assert await _listed(admin, held) == []
    assert (await _post(admin, held, "approve")).status_code == 409


async def test_a_refusal_whose_answer_was_lost_keeps_its_reason(
    admin: httpx.AsyncClient, owner: Sessions, writer: Sessions, mcp: Mcp
) -> None:
    """Every answer was lost; the reason comes from the audit row."""
    held, case = await _held_reship(owner, writer)
    async with owner() as session:
        await session.execute(
            update(Payment)
            .where(Payment.id == case.payment_id)
            .values(refunded_amount_paise=1000, refunded_at=ANCHOR, status="refunded")
        )
        await session.commit()
    mcp.lose_reply = True

    responses = [await _post(admin, held, "approve") for _ in range(2)]

    for response in responses:
        assert response.status_code == 409
        assert reships.ORDER_REFUNDED in response.json()["detail"]
    stored = await _stored(owner, held)
    assert stored.run.graph_state["reason"] == "order_already_refunded"
