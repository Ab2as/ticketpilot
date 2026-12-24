"""Two visitors of the public demo, from the HTTP API to the real MCP server and its database."""

import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime, timedelta

import httpx
import httpx2
import pytest
from pydantic import SecretStr
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from starlette.types import ASGIApp

from app.agents.approvals import ApprovalService
from app.agents.events import RunEventBus
from app.agents.mcp_client import McpToolClient, ToolClient
from app.agents.runner import AgentRunner
from app.api.admin_actions import get_approval_service
from app.api.tickets import get_agent_runner
from app.core.config import Settings, get_settings
from app.core.db import get_session
from app.demo.cleanup import delete_expired_visitors
from app.main import app as api_app
from app.models.business import Customer, Order, Payment
from app.models.demo import DemoSession
from tests.agents.fakes import (
    FakeLLM,
    propose_refund_step,
    review_step,
    tool_step,
    triage_step,
)
from tests.api.conftest import ORIGIN, DemoClient
from tests.db import migrate, seed, temporary_database

pytestmark = pytest.mark.anyio

Sessions = async_sessionmaker[AsyncSession]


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


class Demo:
    """The API with the real MCP server behind it; the model's answers are scripted."""

    def __init__(self, owner: Sessions, mcp_app: ASGIApp, token: str) -> None:
        self.owner = owner
        self._settings = Settings(
            database_url="postgresql+asyncpg://unused/unused",
            env="test",
            allowed_origins=[ORIGIN],
            demo_tickets_per_visitor_hour=100,
            demo_tickets_per_ip_hour=100,
            demo_tickets_per_ip_day=100,
            demo_starts_per_ip_hour=100,
            demo_starts_per_ip_day=100,
            agent_retry_backoff_seconds=0,
        )

        def tools() -> AbstractAsyncContextManager[ToolClient]:
            return McpToolClient(
                "http://127.0.0.1:8001/mcp",
                SecretStr(token),
                timeout_seconds=10,
                transport=httpx2.ASGITransport(app=mcp_app),
            )

        self._tools = tools

        async def session() -> AsyncIterator[AsyncSession]:
            async with owner() as opened:
                yield opened

        service = ApprovalService(sessionmaker=owner, tools_factory=tools, settings=self._settings)
        api_app.dependency_overrides[get_session] = session
        api_app.dependency_overrides[get_settings] = lambda: self._settings
        api_app.dependency_overrides[get_approval_service] = lambda: service

    async def payment(self, client: DemoClient, key: str) -> Payment:
        """The newest payment of the customer: for demo1, the duplicate charge."""
        async with self.owner() as session:
            return (
                await session.scalars(
                    select(Payment)
                    .join(Order, Payment.order_id == Order.id)
                    .where(Order.customer_id == client.customers[key])
                    .order_by(Payment.created_at.desc())
                    .limit(1)
                )
            ).one()

    async def refund(self, client: DemoClient, key: str) -> tuple[Payment, dict[str, object]]:
        """A ticket whose agent proposes a full refund. Returns the payment and the action."""
        payment = await self.payment(client, key)
        llm = FakeLLM(
            [
                triage_step(category="billing_issue", needs_action=True),
                tool_step("get_payments"),
                propose_refund_step(str(payment.id), payment.amount_paise),
                review_step(),
            ]
        )
        runner = AgentRunner(
            sessionmaker=self.owner,
            llm=llm,
            tools_factory=self._tools,
            settings=self._settings,
            bus=RunEventBus(),
        )
        api_app.dependency_overrides[get_agent_runner] = lambda: runner
        created = await client.new_ticket(customer_id=str(client.customers[key]))
        assert created.status_code == 202
        detail = (await client.get(f"/tickets/{created.json()['ticket_id']}")).json()
        [action] = detail["actions"]
        return payment, action

    async def refunded(self, payment: Payment) -> int:
        async with self.owner() as session:
            return (await session.get_one(Payment, payment.id)).refunded_amount_paise


@pytest.fixture
async def demo(owner: Sessions, mcp_app: ASGIApp, auth_token: str) -> AsyncIterator[Demo]:
    yield Demo(owner, mcp_app, auth_token)
    api_app.dependency_overrides.clear()


@pytest.fixture
async def visitors(demo: Demo) -> AsyncIterator[tuple[DemoClient, DemoClient]]:
    async with DemoClient() as a, DemoClient() as b:
        await a.start_demo()
        await b.start_demo()
        yield a, b


async def _post(client: DemoClient, action: dict[str, object], verb: str) -> httpx.Response:
    return await client.post(f"/demo/actions/{action['action_id']}/{verb}", json={})


async def test_two_visitors_each_get_the_demo1_refund_and_undo_only_their_own(
    demo: Demo, visitors: tuple[DemoClient, DemoClient]
) -> None:
    a, b = visitors
    a_payment, a_action = await demo.refund(a, "duplicate_charge")
    b_payment, b_action = await demo.refund(b, "duplicate_charge")

    assert (a_action["status"], b_action["status"]) == ("executed", "executed")
    assert await demo.refunded(a_payment) == a_payment.amount_paise
    assert await demo.refunded(b_payment) == b_payment.amount_paise

    assert (await _post(a, b_action, "undo")).status_code == 404
    assert await demo.refunded(b_payment) == b_payment.amount_paise
    assert (await _post(a, a_action, "undo")).status_code == 200
    assert await demo.refunded(a_payment) == 0
    assert await demo.refunded(b_payment) == b_payment.amount_paise


async def test_only_the_owner_can_approve_a_held_refund(
    demo: Demo, visitors: tuple[DemoClient, DemoClient]
) -> None:
    a, b = visitors
    payment, action = await demo.refund(a, "high_value_refund")
    assert action["status"] == "pending_approval"

    assert (await _post(b, action, "approve")).status_code == 404
    assert await demo.refunded(payment) == 0
    response = await _post(a, action, "approve")

    assert (response.status_code, response.json()["status"]) == (200, "executed")
    assert await demo.refunded(payment) == payment.amount_paise


async def test_cleanup_of_one_visitor_leaves_the_refund_of_the_other(
    demo: Demo, visitors: tuple[DemoClient, DemoClient]
) -> None:
    a, b = visitors
    a_payment, a_action = await demo.refund(a, "duplicate_charge")
    b_payment, b_action = await demo.refund(b, "duplicate_charge")
    assert (await _post(a, a_action, "undo")).status_code == 200  # adds its own audit row
    async with demo.owner() as session:
        of_a = select(Customer.demo_session_id).where(
            Customer.id == a.customers["duplicate_charge"]
        )
        await session.execute(
            update(DemoSession)
            .where(DemoSession.id == of_a.scalar_subquery())
            .values(expires_at=datetime.now(UTC) - timedelta(seconds=1))
        )
        await session.commit()

    result = await delete_expired_visitors(demo.owner, now=datetime.now(UTC))

    assert (result.deleted, result.failed) == (1, 0)
    async with demo.owner() as session:
        assert await session.get(Payment, a_payment.id) is None
    assert await demo.refunded(b_payment) == b_payment.amount_paise
    assert (await _post(b, b_action, "undo")).status_code == 200


async def test_an_unknown_action_is_404(visitors: tuple[DemoClient, DemoClient]) -> None:
    unknown: dict[str, object] = {"action_id": uuid.uuid4()}
    for verb in ("approve", "reject", "undo"):
        assert (await _post(visitors[0], unknown, verb)).status_code == 404
