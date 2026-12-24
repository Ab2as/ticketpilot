"""End to end: the agent graph scores and routes an action through the real MCP server.

Seeded demo customers, the real issue_refund/record_risk tools and the server clock pinned to
the seed anchor, so refunds_last_30_days counts exactly as in the demo. Own database: it writes.
"""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from starlette.types import ASGIApp

from app.agents.graph import AgentResult, TicketContext, run_resolver
from app.agents.mcp_client import McpToolClient, ToolResult
from app.agents.replies import NEEDS_HUMAN_REPLY, reship_reply
from app.core.config import Settings
from app.models.business import Customer, Order, Payment, Shipment
from app.models.enums import ActionStatus, PaymentStatus
from app.models.support import Action, AgentRun, Ticket
from seed.data import ANCHOR, DEMO_CUSTOMERS
from tests.agents.fakes import (
    FakeLLM,
    propose_refund_step,
    propose_reship_step,
    review_step,
    tool_step,
    triage_step,
)
from tests.db import migrate, seed, temporary_database
from ticketpilot_mcp import reships
from ticketpilot_mcp.db import create_read_only_engine, create_write_engine
from ticketpilot_mcp.kb_search import FullTextKbSearcher
from ticketpilot_mcp.server import build_app, build_server

pytestmark = pytest.mark.anyio

Sessions = async_sessionmaker[AsyncSession]
URL = "http://127.0.0.1:8001/mcp"


@pytest.fixture(scope="module")
def flow_db_url() -> Iterator[str]:
    with temporary_database() as url:
        migrate(url)
        seed(url)
        yield url


@pytest.fixture
async def owner(flow_db_url: str) -> AsyncIterator[Sessions]:
    engine = create_async_engine(flow_db_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
async def app(flow_db_url: str, auth_token: str) -> AsyncIterator[ASGIApp]:
    read, write = create_read_only_engine(flow_db_url), create_write_engine(flow_db_url)
    server = build_server(
        async_sessionmaker(read),
        FullTextKbSearcher(),
        write_sessionmaker=async_sessionmaker(write),
        clock=lambda: ANCHOR,
        auto_refund_cap_paise=200_000,
    )
    mcp_app = build_app(server, auth_token, allowed_hosts=["127.0.0.1:*"])
    async with server.session_manager.run():
        yield mcp_app
    await read.dispose()
    await write.dispose()


async def _start_run(
    owner: Sessions, customer_id: uuid.UUID, body: str = "Please refund"
) -> tuple[TicketContext, uuid.UUID]:
    """A ticket and its agent_runs row, as the runner saves them before the graph runs."""
    async with owner() as session:
        ticket = Ticket(customer_id=customer_id, subject="Help", body=body, status="open")
        session.add(ticket)
        await session.flush()
        run = AgentRun(
            ticket_id=ticket.id,
            graph_state={},
            steps=[],
            tokens_in=0,
            tokens_out=0,
            cost_micro_usd=0,
            latency_ms=0,
        )
        session.add(run)
        await session.commit()
        context = TicketContext(
            ticket_id=ticket.id, customer_id=customer_id, subject=ticket.subject, body=ticket.body
        )
        return context, run.id


async def _refundable_payment(owner: Sessions, customer_id: uuid.UUID) -> Payment:
    async with owner() as session:
        payment = await session.scalar(
            select(Payment)
            .join(Order, Payment.order_id == Order.id)
            .where(
                Order.customer_id == customer_id,
                Payment.status == PaymentStatus.SUCCEEDED.value,
                Payment.refunded_amount_paise == 0,
            )
            .order_by(Payment.created_at)
            .limit(1)
        )
        assert payment is not None
        return payment


async def _run(
    app: ASGIApp, auth_token: str, owner: Sessions, key: str, amount_paise: int | None = None
) -> tuple[AgentResult, Action, Payment]:
    demo = next(d for d in DEMO_CUSTOMERS if d.key == key)
    payment = await _refundable_payment(owner, demo.id)
    ticket, run_id = await _start_run(owner, demo.id)
    llm = FakeLLM(
        [
            triage_step(category="billing_issue", needs_action=True),
            tool_step("get_payments"),
            propose_refund_step(str(payment.id), amount_paise or payment.amount_paise),
            review_step(),
        ]
    )
    settings = Settings(
        database_url="postgresql+asyncpg://unused/unused", agent_retry_backoff_seconds=0
    )
    client = McpToolClient(
        URL, SecretStr(auth_token), timeout_seconds=10, transport=httpx2.ASGITransport(app=app)
    )
    async with client as tools:
        result = await run_resolver(ticket, llm=llm, tools=tools, settings=settings, run_id=run_id)
    async with owner() as session:
        action = await session.scalar(select(Action).where(Action.run_id == run_id))
        refreshed = await session.get(Payment, payment.id)
    assert action is not None and refreshed is not None
    return result, action, refreshed


@pytest.mark.parametrize(
    ("key", "score", "status", "outcome", "refunded"),
    [
        ("duplicate_charge", 20, ActionStatus.EXECUTED, "action_executed", True),  # demo1
        ("many_refunds", 80, ActionStatus.BLOCKED, "needs_human", False),  # demo5
        ("high_value_refund", 45, ActionStatus.PENDING_APPROVAL, "awaiting_approval", False),
    ],
)
async def test_demo_refunds_are_scored_and_routed(
    app: ASGIApp,
    auth_token: str,
    owner: Sessions,
    key: str,
    score: int,
    status: ActionStatus,
    outcome: str,
    refunded: bool,
) -> None:
    result, action, payment = await _run(app, auth_token, owner, key)

    assert result.outcome == outcome
    assert action.status == status
    assert action.risk_score == score
    assert action.risk_breakdown is not None
    assert sum(f["points"] for f in action.risk_breakdown["factors"]) == score
    assert (payment.refunded_amount_paise > 0) is refunded


async def test_a_small_low_risk_refund_without_a_duplicate_charge_waits_for_a_person(
    app: ASGIApp, auth_token: str, owner: Sessions
) -> None:
    # demo3 paid once. Before this rule, a wrong proposal that the reviewer let through ran.
    result, action, payment = await _run(app, auth_token, owner, "pro_cancel", amount_paise=500)

    assert result.outcome == "awaiting_approval"
    assert action.status == ActionStatus.PENDING_APPROVAL
    assert action.risk_breakdown is not None
    assert action.risk_breakdown["route_reasons"] == ["not_a_confirmed_duplicate"]
    assert payment.refunded_amount_paise == 0


def _demo_id(key: str) -> uuid.UUID:
    return next(d.id for d in DEMO_CUSTOMERS if d.key == key)


async def _run_reship(
    app: ASGIApp,
    auth_token: str,
    owner: Sessions,
    customer_id: uuid.UUID,
    order_id: uuid.UUID | None = None,
    body: str = "My parcel is lost, please send it again",
    after_scoring: Callable[[], Awaitable[None]] | None = None,
) -> tuple[AgentResult, Action, int]:
    """The result, the audit row and how many reshipments the order has now."""
    async with owner() as session:
        order_id = order_id or await session.scalar(
            select(Order.id).where(Order.customer_id == customer_id)
        )
    ticket, run_id = await _start_run(owner, customer_id, body)
    llm = FakeLLM(
        [
            triage_step(needs_action=True),
            tool_step("get_orders"),
            tool_step("get_shipment", order_id=str(order_id)),
            propose_reship_step(str(order_id)),
            review_step(),
        ]
    )
    settings = Settings(
        database_url="postgresql+asyncpg://unused/unused", agent_retry_backoff_seconds=0
    )
    client = McpToolClient(
        URL, SecretStr(auth_token), timeout_seconds=10, transport=httpx2.ASGITransport(app=app)
    )

    class Tools:
        async def call(self, name: str, args: dict[str, Any]) -> ToolResult:
            answer = await client.call(name, args)
            if name == "record_risk" and after_scoring is not None:
                await after_scoring()
            return answer

    async with client:
        result = await run_resolver(
            ticket, llm=llm, tools=Tools(), settings=settings, run_id=run_id
        )
    async with owner() as session:
        action = await session.scalar(select(Action).where(Action.run_id == run_id))
        reshipments = await session.scalar(
            select(func.count(Shipment.id)).where(
                Shipment.order_id == order_id, Shipment.is_reshipment
            )
        )
    assert action is not None
    return result, action, int(reshipments or 0)


@pytest.mark.parametrize(
    ("key", "score", "reasons"),
    [
        (
            "delayed_shipment",  # demo2: free plan, Rs 6,196
            35,
            ["score_needs_approval", "above_auto_refund_cap", "not_confirmed_lost"],
        ),
        ("lost_package", 35, ["score_needs_approval", "above_auto_refund_cap"]),  # demo6
    ],
)
async def test_demo_reships_wait_for_a_person(
    app: ASGIApp, auth_token: str, owner: Sessions, key: str, score: int, reasons: list[str]
) -> None:
    result, action, reshipments = await _run_reship(app, auth_token, owner, _demo_id(key))

    assert result.outcome == "awaiting_approval"
    assert (action.status, action.risk_score) == (ActionStatus.PENDING_APPROVAL, score)
    assert action.risk_breakdown is not None
    assert action.risk_breakdown["route_reasons"] == reasons
    assert reshipments == 0


async def _small_lost_order(owner: Sessions, customer_id: uuid.UUID) -> uuid.UUID:
    async with owner() as session:
        order = Order(customer_id=customer_id, status="shipped", items=[], amount_paise=59_900)
        session.add(order)
        await session.flush()
        session.add(Shipment(order_id=order.id, carrier="Ekart", status="lost", created_at=ANCHOR))
        session.add(
            Payment(
                order_id=order.id,
                amount_paise=59_900,
                status="succeeded",
                gateway_ref=uuid.uuid4().hex,
            )
        )
        await session.commit()
        return order.id


async def test_a_small_lost_order_is_reshipped_without_a_person(
    app: ASGIApp, auth_token: str, owner: Sessions
) -> None:
    customer_id = await _new_customer(owner)
    order_id = await _small_lost_order(owner, customer_id)

    result, action, reshipments = await _run_reship(app, auth_token, owner, customer_id, order_id)

    assert (result.outcome, result.draft_reply) == ("action_executed", reship_reply())
    assert (action.status, action.risk_score, reshipments) == (ActionStatus.EXECUTED, 10, 1)


async def _new_customer(owner: Sessions) -> uuid.UUID:
    async with owner() as session:
        customer = Customer(
            name="T",
            email=f"{uuid.uuid4().hex}@example.com",
            plan="pro",
            lifetime_value_paise=10**9,
        )
        session.add(customer)
        await session.commit()
        return customer.id


async def _place_order(owner: Sessions, customer_id: uuid.UUID, status: str) -> None:
    async with owner() as session:
        session.add(
            Order(
                customer_id=customer_id,
                status=status,
                items=[],
                amount_paise=69_900,
                created_at=ANCHOR,
            )
        )
        await session.commit()


async def test_a_lost_order_beside_another_one_waits_for_a_person(
    app: ASGIApp, auth_token: str, owner: Sessions
) -> None:
    """The model asked for a reship of the lost order; the customer may mean the other one."""
    customer_id = await _new_customer(owner)
    order_id = await _small_lost_order(owner, customer_id)
    await _place_order(owner, customer_id, "shipped")

    result, action, reshipments = await _run_reship(
        app, auth_token, owner, customer_id, order_id, body="The new one has not come, resend it"
    )

    assert result.outcome == "awaiting_approval"
    assert action.risk_breakdown is not None
    assert action.risk_breakdown["route_reasons"] == ["customer_has_other_orders"]
    assert (action.status, reshipments) == (ActionStatus.PENDING_APPROVAL, 0)


async def test_an_order_placed_between_scoring_and_execution_sends_it_to_a_person(
    app: ASGIApp, auth_token: str, owner: Sessions
) -> None:
    customer_id = await _new_customer(owner)
    order_id = await _small_lost_order(owner, customer_id)

    result, action, reshipments = await _run_reship(
        app,
        auth_token,
        owner,
        customer_id,
        order_id,
        after_scoring=lambda: _place_order(owner, customer_id, "paid"),
    )

    assert (result.outcome, result.reason) == ("needs_human", "action_failed")
    assert result.draft_reply == NEEDS_HUMAN_REPLY
    assert (action.status, action.error) == (ActionStatus.FAILED, reships.NO_LONGER_AUTO)
    assert reshipments == 0


async def test_a_small_lost_order_waits_when_the_customer_wants_money_back(
    app: ASGIApp, auth_token: str, owner: Sessions
) -> None:
    demo = next(d for d in DEMO_CUSTOMERS if d.key == "pro_cancel")
    order_id = await _small_lost_order(owner, demo.id)

    result, action, reshipments = await _run_reship(
        app, auth_token, owner, demo.id, order_id, body="Parcel lost, paise wapas karo"
    )

    assert (result.outcome, action.status) == ("awaiting_approval", ActionStatus.PENDING_APPROVAL)
    assert action.risk_breakdown is not None
    assert "customer_asked_for_money_back" in action.risk_breakdown["route_reasons"]
    assert reshipments == 0


async def test_reshipping_a_refunded_order_hands_over_with_the_reason(
    app: ASGIApp, auth_token: str, owner: Sessions
) -> None:
    demo = next(d for d in DEMO_CUSTOMERS if d.key == "locked_out")
    order_id = await _small_lost_order(owner, demo.id)
    async with owner() as session:
        await session.execute(
            update(Payment)
            .where(Payment.order_id == order_id)
            .values(refunded_amount_paise=100, refunded_at=ANCHOR, status="partially_refunded")
        )
        await session.commit()

    result, action, reshipments = await _run_reship(app, auth_token, owner, demo.id, order_id)

    assert (result.outcome, result.reason) == ("needs_human", "order_already_refunded")
    assert result.draft_reply == NEEDS_HUMAN_REPLY
    assert (action.status, reshipments) == (ActionStatus.FAILED, 0)
