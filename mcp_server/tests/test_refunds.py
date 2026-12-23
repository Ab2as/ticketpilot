"""issue_refund and record_risk: dry run, risk gate, idempotency, audit log and the refund rules.

Run against a real database.

These tests write, so they use their own seeded database instead of the shared read-only one.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError
from sqlalchemy import select, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.models.business import Customer, Order, Payment
from app.models.enums import ActionStatus, PaymentStatus
from app.models.support import Action, AgentRun, Ticket
from seed.data import ANCHOR
from tests.db import migrate, seed, temporary_database
from ticketpilot_mcp import actions
from ticketpilot_mcp.actions import (
    IssueRefundInput,
    RecordRiskInput,
    RecordRiskOut,
    RefundResultOut,
)
from ticketpilot_mcp.db import create_read_only_engine, create_write_engine

pytestmark = pytest.mark.anyio

Sessions = async_sessionmaker[AsyncSession]
NO_CAP = 10**12  # most tests are about other rules; the cap tests pass CAP


@pytest.fixture(scope="module")
def write_db_url() -> Iterator[str]:
    with temporary_database() as url:
        migrate(url)
        seed(url)
        yield url


@pytest.fixture
async def owner(write_db_url: str) -> AsyncIterator[Sessions]:
    """Unrestricted access for test setup and for checking what was written."""
    engine = create_async_engine(write_db_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
async def write_engine(write_db_url: str) -> AsyncIterator[AsyncEngine]:
    engine = create_write_engine(write_db_url)
    yield engine
    await engine.dispose()


@pytest.fixture
def writer(write_engine: AsyncEngine) -> Sessions:
    return async_sessionmaker(write_engine)


@dataclass(frozen=True)
class PaymentCase:
    customer_id: uuid.UUID
    payment_id: uuid.UUID
    amount_paise: int
    run_id: uuid.UUID


_used_payments: set[uuid.UUID] = set()


async def _fresh_case(owner: Sessions) -> PaymentCase:
    """A succeeded, never-refunded payment no other test has used, plus an agent run to log to."""
    async with owner() as session:
        rows = await session.execute(
            select(Payment.id, Order.customer_id, Payment.amount_paise)
            .join(Order, Payment.order_id == Order.id)
            .where(
                Payment.status == PaymentStatus.SUCCEEDED.value,
                Payment.refunded_amount_paise == 0,
                Payment.amount_paise >= 1000,
            )
            .order_by(Payment.id)
        )
        payment_id, customer_id, amount = next(r for r in rows if r[0] not in _used_payments)
        _used_payments.add(payment_id)
        ticket_id = await session.scalar(
            select(Ticket.id).where(Ticket.customer_id == customer_id).limit(1)
        )
        if ticket_id is None:
            ticket = Ticket(
                customer_id=customer_id, subject="Refund", body="Please refund", status="open"
            )
            session.add(ticket)
            await session.flush()
            ticket_id = ticket.id
        run = AgentRun(
            ticket_id=ticket_id,
            graph_state={},
            steps=[],
            tokens_in=0,
            tokens_out=0,
            cost_micro_usd=0,
            latency_ms=0,
        )
        session.add(run)
        await session.commit()
        return PaymentCase(customer_id, payment_id, amount, run.id)


@pytest.fixture
async def case(owner: Sessions) -> PaymentCase:
    return await _fresh_case(owner)


def _params(case: PaymentCase, **overrides: Any) -> IssueRefundInput:
    fields: dict[str, Any] = {
        "customer_id": case.customer_id,
        "run_id": case.run_id,
        "idempotency_key": f"{case.run_id}:0",
        "payment_id": case.payment_id,
        "amount_paise": 500,
        "reason": "Duplicate charge",
        "dry_run": True,
    }
    return IssueRefundInput(**(fields | overrides))


async def _refund(writer: Sessions, params: IssueRefundInput, cap: int = NO_CAP) -> RefundResultOut:
    async with writer() as session:
        return await actions.issue_refund(session, params, now=ANCHOR, auto_cap_paise=cap)


async def _record_risk(
    writer: Sessions,
    params: IssueRefundInput,
    route: str = "auto",
    score: int = 20,
    cap: int = NO_CAP,
    **overrides: Any,
) -> RecordRiskOut:
    fields: dict[str, Any] = {
        "customer_id": params.customer_id,
        "run_id": params.run_id,
        "idempotency_key": params.idempotency_key,
        "risk_score": score,
        "risk_breakdown": {"factors": [{"factor": "amount", "points": score}]},
        "route": route,
    }
    async with writer() as session:
        return await actions.record_risk(
            session, RecordRiskInput(**(fields | overrides)), auto_cap_paise=cap
        )


async def _cleared(writer: Sessions, params: IssueRefundInput) -> RefundResultOut:
    """Dry run, then score it low risk so it may run automatically."""
    result = await _refund(writer, params)
    await _record_risk(writer, params)
    return result


async def _payment(owner: Sessions, payment_id: uuid.UUID) -> Payment:
    async with owner() as session:
        payment = await session.get(Payment, payment_id)
        assert payment is not None
        return payment


async def _actions_for(owner: Sessions, key: str) -> list[Action]:
    async with owner() as session:
        return list(await session.scalars(select(Action).where(Action.idempotency_key == key)))


# --- dry run ---------------------------------------------------------------------------------


async def test_dry_run_changes_no_payment_data(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    before = await _payment(owner, case.payment_id)

    result = await _refund(writer, _params(case))

    after = await _payment(owner, case.payment_id)
    assert result.ok and result.dry_run
    assert result.refundable_before_paise == case.amount_paise
    assert result.refundable_after_paise == case.amount_paise - 500
    assert (after.refunded_amount_paise, after.refunded_at, after.status) == (
        before.refunded_amount_paise,
        before.refunded_at,
        before.status,
    )


async def test_dry_run_is_recorded_in_audit_log(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    params = _params(case)

    result = await _refund(writer, params)

    [row] = await _actions_for(owner, params.idempotency_key)
    assert row.id == result.action_id
    assert row.tool == "issue_refund"
    assert row.run_id == case.run_id
    assert row.status == ActionStatus.PROPOSED
    assert row.executed_at is None and row.undo_payload is None
    assert row.risk_score is None  # not scored yet
    assert row.params == {
        "customer_id": str(case.customer_id),
        "payment_id": str(case.payment_id),
        "amount_paise": 500,
        "reason": "Duplicate charge",
    }
    assert row.dry_run_result is not None and row.dry_run_result["ok"] is True


async def test_invalid_dry_run_is_recorded_as_failed(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    params = _params(case, amount_paise=case.amount_paise + 1)

    result = await _refund(writer, params)

    [row] = await _actions_for(owner, params.idempotency_key)
    assert not result.ok
    assert row.status == ActionStatus.FAILED
    assert row.dry_run_result is not None and row.dry_run_result["error"] == result.error


# --- execution and idempotency ---------------------------------------------------------------


async def test_execute_refunds_and_stores_undo_payload(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _cleared(writer, _params(case))

    result = await _refund(writer, _params(case, dry_run=False))

    payment = await _payment(owner, case.payment_id)
    [row] = await _actions_for(owner, f"{case.run_id}:0")
    assert result.ok and not result.dry_run and not result.replayed
    assert payment.refunded_amount_paise == 500
    assert payment.refunded_at == ANCHOR
    assert payment.status == PaymentStatus.PARTIALLY_REFUNDED
    assert row.status == ActionStatus.EXECUTED
    assert row.executed_at == ANCHOR
    assert row.undo_payload == {
        "payment_id": str(case.payment_id),
        "amount_paise": 500,
        "previous_refunded_amount_paise": 0,
        "previous_refunded_at": None,
        "previous_status": PaymentStatus.SUCCEEDED.value,
    }


async def test_full_refund_marks_payment_refunded(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _cleared(writer, _params(case, amount_paise=case.amount_paise))
    await _refund(writer, _params(case, amount_paise=case.amount_paise, dry_run=False))

    payment = await _payment(owner, case.payment_id)
    assert payment.refunded_amount_paise == case.amount_paise
    assert payment.status == PaymentStatus.REFUNDED


async def test_same_idempotency_key_twice_refunds_once(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _cleared(writer, _params(case))
    first = await _refund(writer, _params(case, dry_run=False))

    second = await _refund(writer, _params(case, dry_run=False))

    payment = await _payment(owner, case.payment_id)
    assert payment.refunded_amount_paise == 500
    assert second.ok and second.replayed
    assert second.action_id == first.action_id
    assert len(await _actions_for(owner, f"{case.run_id}:0")) == 1


async def test_concurrent_executes_with_same_key_refund_once(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _cleared(writer, _params(case))

    results = await asyncio.gather(
        *(_refund(writer, _params(case, dry_run=False)) for _ in range(3))
    )

    payment = await _payment(owner, case.payment_id)
    assert payment.refunded_amount_paise == 500
    assert all(r.ok for r in results)
    assert sum(not r.replayed for r in results) == 1


async def test_repeated_dry_run_returns_stored_result(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    first = await _refund(writer, _params(case))

    second = await _refund(writer, _params(case))

    assert second.replayed and second.action_id == first.action_id
    assert len(await _actions_for(owner, f"{case.run_id}:0")) == 1


async def test_execute_without_dry_run_is_rejected(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    with pytest.raises(ToolError, match="dry run"):
        await _refund(writer, _params(case, dry_run=False))

    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 0


async def test_execute_after_failed_dry_run_is_rejected(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    too_much = case.amount_paise + 1
    await _refund(writer, _params(case, amount_paise=too_much))

    with pytest.raises(ToolError, match="dry run"):
        await _refund(writer, _params(case, amount_paise=too_much, dry_run=False))

    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 0


@pytest.mark.parametrize(
    "change",
    [{"amount_paise": 600}, {"reason": "Something else"}, {"payment_id": "other"}],
)
async def test_same_key_with_different_params_is_rejected(
    owner: Sessions, writer: Sessions, case: PaymentCase, change: dict[str, Any]
) -> None:
    if change.get("payment_id") == "other":
        change = {"payment_id": uuid.uuid4()}
    await _refund(writer, _params(case))

    with pytest.raises(ToolError, match="different"):
        await _refund(writer, _params(case, dry_run=False, **change))

    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 0


async def test_same_key_from_another_run_is_rejected(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    other = await _fresh_case(owner)
    await _refund(writer, _params(case))

    with pytest.raises(ToolError, match="different"):
        await _refund(writer, _params(case, run_id=other.run_id, dry_run=False))


async def test_execute_revalidates_after_payment_changed(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _cleared(writer, _params(case, amount_paise=case.amount_paise))
    async with owner() as session:  # refunded elsewhere between dry run and execute
        await session.execute(
            update(Payment)
            .where(Payment.id == case.payment_id)
            .values(refunded_amount_paise=100, status=PaymentStatus.PARTIALLY_REFUNDED.value)
        )
        await session.commit()

    result = await _refund(writer, _params(case, amount_paise=case.amount_paise, dry_run=False))

    [row] = await _actions_for(owner, f"{case.run_id}:0")
    assert not result.ok and result.error == actions.EXCEEDS_REFUNDABLE
    assert row.status == ActionStatus.FAILED
    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 100


# --- risk gate -------------------------------------------------------------------------------


async def test_dry_run_reports_what_was_already_refunded(
    writer: Sessions, case: PaymentCase
) -> None:
    fresh = await _refund(writer, _params(case))
    await _record_risk(writer, _params(case))
    await _refund(writer, _params(case, dry_run=False))

    second = await _refund(writer, _params(case, idempotency_key=f"{case.run_id}:1"))

    assert fresh.previously_refunded_paise == 0
    assert second.previously_refunded_paise == 500


async def test_record_risk_stores_score_and_breakdown(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    params = _params(case)
    await _refund(writer, params)

    result = await _record_risk(writer, params, route="auto", score=20)

    [row] = await _actions_for(owner, params.idempotency_key)
    assert result.status == ActionStatus.PROPOSED  # auto: still waiting to execute
    assert row.risk_score == 20
    assert row.risk_breakdown == {
        "factors": [{"factor": "amount", "points": 20}],
        "route": "auto",
    }
    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 0


@pytest.mark.parametrize(
    ("route", "score", "status"),
    [("approval", 45, ActionStatus.PENDING_APPROVAL), ("blocked", 80, ActionStatus.BLOCKED)],
)
async def test_held_actions_get_their_status_and_cannot_execute(
    owner: Sessions,
    writer: Sessions,
    case: PaymentCase,
    route: str,
    score: int,
    status: ActionStatus,
) -> None:
    params = _params(case)
    await _refund(writer, params)

    await _record_risk(writer, params, route=route, score=score)

    [row] = await _actions_for(owner, params.idempotency_key)
    assert row.status == status
    with pytest.raises(ToolError, match="not cleared"):
        await _refund(writer, _params(case, dry_run=False))
    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 0


async def test_unscored_action_cannot_execute(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _refund(writer, _params(case))

    with pytest.raises(ToolError, match="not cleared"):
        await _refund(writer, _params(case, dry_run=False))

    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 0


async def test_auto_route_above_the_cap_is_rejected(writer: Sessions, case: PaymentCase) -> None:
    params = _params(case)  # 500 paise
    await _refund(writer, params)

    with pytest.raises(ToolError, match="cap"):
        await _record_risk(writer, params, route="auto", score=10, cap=499)
    await _record_risk(writer, params, route="approval", score=10, cap=499)  # allowed


async def test_execute_above_the_cap_is_refused_even_if_scored_auto(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    params = _params(case)  # 500 paise, scored auto under a generous cap...
    await _cleared(writer, params)

    with pytest.raises(ToolError, match="not cleared"):  # ...then executed under a lower one
        await _refund(writer, _params(case, dry_run=False), cap=499)

    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 0


async def test_auto_route_with_a_score_that_needs_approval_is_rejected(
    writer: Sessions, case: PaymentCase
) -> None:
    params = _params(case)
    await _refund(writer, params)

    with pytest.raises(ToolError, match="auto"):
        await _record_risk(writer, params, route="auto", score=30)


@pytest.mark.parametrize("field", ["run_id", "customer_id"])
async def test_record_risk_for_another_run_or_customer_is_rejected(
    writer: Sessions, case: PaymentCase, field: str
) -> None:
    params = _params(case)
    await _refund(writer, params)

    with pytest.raises(ToolError, match="no proposed action"):
        await _record_risk(writer, params, **{field: uuid.uuid4()})


async def test_record_risk_on_unknown_key_or_failed_dry_run_is_rejected(
    writer: Sessions, case: PaymentCase
) -> None:
    failed = _params(case, amount_paise=case.amount_paise + 1)
    await _refund(writer, failed)

    with pytest.raises(ToolError, match="no proposed action"):
        await _record_risk(writer, _params(case, idempotency_key="unknown"))
    with pytest.raises(ToolError, match="already scored or not waiting"):
        await _record_risk(writer, failed)


async def test_record_risk_retry_with_same_values_is_a_replay(
    writer: Sessions, case: PaymentCase
) -> None:
    params = _params(case)
    await _refund(writer, params)
    first = await _record_risk(writer, params, route="approval", score=45)

    second = await _record_risk(writer, params, route="approval", score=45)

    assert second == first
    with pytest.raises(ToolError, match="already scored or not waiting"):
        await _record_risk(writer, params, route="auto", score=10)


# --- refund rules ----------------------------------------------------------------------------


async def test_over_refund_is_rejected(writer: Sessions, case: PaymentCase) -> None:
    result = await _refund(writer, _params(case, amount_paise=case.amount_paise + 1))

    assert not result.ok and result.error == actions.EXCEEDS_REFUNDABLE


async def test_over_refund_after_partial_refund_is_rejected(
    writer: Sessions, case: PaymentCase
) -> None:
    await _cleared(writer, _params(case))
    await _refund(writer, _params(case, dry_run=False))
    rest = case.amount_paise - 500

    result = await _refund(
        writer, _params(case, idempotency_key=f"{case.run_id}:1", amount_paise=rest + 1)
    )

    assert not result.ok and result.error == actions.EXCEEDS_REFUNDABLE


async def test_fully_refunded_payment_cannot_be_refunded_again(
    writer: Sessions, case: PaymentCase
) -> None:
    full = case.amount_paise
    await _cleared(writer, _params(case, amount_paise=full))
    await _refund(writer, _params(case, amount_paise=full, dry_run=False))

    result = await _refund(
        writer, _params(case, idempotency_key=f"{case.run_id}:1", amount_paise=1)
    )

    assert not result.ok and result.error == actions.ALREADY_REFUNDED


async def test_another_customers_payment_is_rejected_like_a_missing_one(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    other = await _fresh_case(owner)

    foreign = await _refund(writer, _params(case, payment_id=other.payment_id))
    missing = await _refund(
        writer, _params(case, payment_id=uuid.uuid4(), idempotency_key=f"{case.run_id}:1")
    )

    assert not foreign.ok and foreign.error == actions.PAYMENT_NOT_FOUND
    assert missing.error == foreign.error
    assert foreign.refundable_before_paise is None  # nothing about the payment leaks
    assert (await _payment(owner, other.payment_id)).refunded_amount_paise == 0


async def test_payment_that_was_never_charged_is_rejected(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    async with owner() as session:
        await session.execute(
            update(Payment)
            .where(Payment.id == case.payment_id)
            .values(status=PaymentStatus.FAILED.value)
        )
        await session.commit()

    result = await _refund(writer, _params(case))

    assert not result.ok and result.error == actions.NOT_REFUNDABLE


@pytest.mark.parametrize("amount", [0, -1])
def test_amount_must_be_positive(amount: int) -> None:
    with pytest.raises(ValidationError):
        IssueRefundInput(
            customer_id=uuid.uuid4(),
            run_id=uuid.uuid4(),
            idempotency_key="k",
            payment_id=uuid.uuid4(),
            amount_paise=amount,
            reason="x",
            dry_run=True,
        )


# --- database roles --------------------------------------------------------------------------


async def test_write_role_cannot_touch_other_tables(write_engine: AsyncEngine) -> None:
    async with async_sessionmaker(write_engine)() as session:
        with pytest.raises(DBAPIError, match="permission denied"):
            await session.execute(update(Customer).values(plan="pro"))


async def test_write_role_cannot_change_payment_amounts(write_engine: AsyncEngine) -> None:
    async with async_sessionmaker(write_engine)() as session:
        with pytest.raises(DBAPIError, match="permission denied"):
            await session.execute(update(Payment).values(amount_paise=1))


async def test_read_role_cannot_read_tables_outside_the_read_tools(write_db_url: str) -> None:
    engine = create_read_only_engine(write_db_url)
    try:
        async with async_sessionmaker(engine)() as session:
            with pytest.raises(DBAPIError, match="permission denied"):
                await session.execute(text("SELECT count(*) FROM actions"))
    finally:
        await engine.dispose()
