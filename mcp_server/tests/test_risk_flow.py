"""End to end: the agent graph scores and routes a refund through the real MCP server.

Seeded demo customers, the real issue_refund/record_risk tools and the server clock pinned to
the seed anchor, so refunds_last_30_days counts exactly as in the demo. Own database: it writes.
"""

import uuid
from collections.abc import AsyncIterator, Iterator

import httpx2
import pytest
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from starlette.types import ASGIApp

from app.agents.graph import AgentResult, TicketContext, run_resolver
from app.agents.mcp_client import McpToolClient
from app.core.config import Settings
from app.models.business import Order, Payment
from app.models.enums import ActionStatus, PaymentStatus
from app.models.support import Action, AgentRun, Ticket
from seed.data import ANCHOR, DEMO_CUSTOMERS
from tests.agents.fakes import FakeLLM, propose_refund_step, review_step, tool_step, triage_step
from tests.db import migrate, seed, temporary_database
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


async def _start_run(owner: Sessions, customer_id: uuid.UUID) -> tuple[TicketContext, uuid.UUID]:
    """A ticket and its agent_runs row, as the runner saves them before the graph runs."""
    async with owner() as session:
        ticket = Ticket(
            customer_id=customer_id, subject="Refund", body="Please refund", status="open"
        )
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
