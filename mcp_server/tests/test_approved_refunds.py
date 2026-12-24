"""execute_approved_action and undo_action, against a real database as the writer role."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from sqlalchemy import text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from test_refunds import (
    NO_CAP,
    PaymentCase,
    _action_row_is_free,
    _actions_for,
    _cleared,
    _fresh_case,
    _params,
    _payment,
    _record_risk,
    _refund,
    _same_customer_cases,
)

from app.models.business import Customer, Payment
from app.models.enums import ActionStatus, ApprovalDecision, PaymentStatus
from app.models.support import Action, Approval
from seed.data import ANCHOR
from tests.db import migrate, seed, temporary_database
from ticketpilot_mcp import actions, refunds
from ticketpilot_mcp.actions import UndoInput, UndoResultOut
from ticketpilot_mcp.db import create_write_engine
from ticketpilot_mcp.refunds import RefundResultOut

pytestmark = [pytest.mark.anyio, pytest.mark.usefixtures("duplicate_rule_off")]

Sessions = async_sessionmaker[AsyncSession]


@pytest.fixture(scope="module")
def write_db_url() -> Iterator[str]:
    with temporary_database() as url:
        migrate(url)
        seed(url)
        yield url


@pytest.fixture
async def owner(write_db_url: str) -> AsyncIterator[Sessions]:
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


@pytest.fixture
async def case(owner: Sessions) -> PaymentCase:
    return await _fresh_case(owner)


def _key(case: PaymentCase) -> str:
    return f"{case.run_id}:0"


async def _hold(writer: Sessions, case: PaymentCase, amount: int = 500) -> None:
    """Dry run, then hold the refund for approval."""
    params = _params(case, amount_paise=amount)
    assert (await _refund(writer, params)).ok
    await _record_risk(writer, params, route="approval", score=40)


async def _decide(
    owner: Sessions,
    case: PaymentCase,
    decision: ApprovalDecision = ApprovalDecision.APPROVED,
    edited: dict[str, Any] | None = None,
    status: ActionStatus = ActionStatus.APPROVED,
) -> None:
    """Store a decision the way the admin API does."""
    [action] = await _actions_for(owner, _key(case))
    async with owner() as session:
        session.add(
            Approval(
                action_id=action.id,
                reviewer="r",
                decision=decision.value,
                edited_params=edited,
                decided_at=ANCHOR,
            )
        )
        await session.execute(
            update(Action).where(Action.id == action.id).values(status=status.value)
        )
        await session.commit()


async def _execute(writer: Sessions, case: PaymentCase) -> RefundResultOut:
    async with writer() as session:
        result = await actions.execute_approved_action(
            session, _key(case), now=ANCHOR, auto_cap_paise=200_000
        )
    assert isinstance(result, RefundResultOut)
    return result


async def _undo(writer: Sessions, case: PaymentCase, by: str = "asha") -> UndoResultOut:
    params = UndoInput(idempotency_key=_key(case), requested_by=by)
    async with writer() as session:
        return await actions.undo_action(session, params, now=ANCHOR)


async def _action(owner: Sessions, case: PaymentCase) -> Action:
    [action] = await _actions_for(owner, _key(case))
    return action


async def _make_risky(owner: Sessions, case: PaymentCase) -> None:
    """Free plan, no lifetime value, a large payment that is already partly refunded."""
    async with owner() as session:
        await session.execute(
            update(Customer)
            .where(Customer.id == case.customer_id)
            .values(plan="free", lifetime_value_paise=0)
        )
        await session.execute(
            update(Payment)
            .where(Payment.id == case.payment_id)
            .values(
                amount_paise=20_000_000,
                refunded_amount_paise=100,
                refunded_at=ANCHOR,
                status=PaymentStatus.PARTIALLY_REFUNDED.value,
            )
        )
        await session.commit()


# --- execute_approved_action -----------------------------------------------------------------


async def test_approved_refund_executes_with_the_stored_amount(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _hold(writer, case)
    await _decide(owner, case)

    result = await _execute(writer, case)

    assert result.ok and result.status == ActionStatus.EXECUTED and result.amount_paise == 500
    payment, action = await _payment(owner, case.payment_id), await _action(owner, case)
    assert payment.refunded_amount_paise == 500
    assert action.status == ActionStatus.EXECUTED and action.executed_at == ANCHOR


async def test_concurrent_approved_executions_refund_once(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _hold(writer, case)
    await _decide(owner, case)

    results = await asyncio.gather(*(_execute(writer, case) for _ in range(5)))

    assert all(r.ok and r.amount_paise == 500 for r in results)
    assert sorted(r.replayed for r in results) == [False, True, True, True, True]
    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 500


async def test_edited_amount_is_executed_and_rescored(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    async with owner() as session:
        await session.execute(
            update(Payment).where(Payment.id == case.payment_id).values(amount_paise=20_000_000)
        )
        await session.commit()
    await _hold(writer, case, amount=15_000_000)
    await _decide(owner, case, ApprovalDecision.EDITED, {"amount_paise": 700})

    result = await _execute(writer, case)

    action = await _action(owner, case)
    assert result.ok and result.amount_paise == 700
    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 700
    assert action.params["amount_paise"] == 15_000_000  # what was proposed stays on record
    assert action.undo_payload is not None and action.undo_payload["amount_paise"] == 700
    assert action.risk_breakdown is not None
    points = {f["factor"]: f["points"] for f in action.risk_breakdown["factors"]}
    assert points["amount"] == 0  # scored for 700 paise, not for the proposed amount
    assert action.risk_breakdown["at_proposal"]["risk_score"] == 40
    # A repeat reports the amount really refunded, not the proposed one.
    assert (await _execute(writer, case)).amount_paise == 700


@pytest.mark.parametrize(
    "edited", [{"amount_paise": 500}, {"amount_paise": 501}, {"amount_paise": 0}, {}, None]
)
async def test_edit_that_does_not_lower_the_amount_is_refused(
    owner: Sessions, writer: Sessions, case: PaymentCase, edited: dict[str, Any] | None
) -> None:
    await _hold(writer, case, amount=500)
    await _decide(owner, case, ApprovalDecision.EDITED, edited)

    with pytest.raises(ToolError):
        await _execute(writer, case)

    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 0


async def test_rescore_above_70_blocks_an_approved_refund(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    async with owner() as session:
        await session.execute(
            update(Payment).where(Payment.id == case.payment_id).values(amount_paise=20_000_000)
        )
        await session.commit()
    await _hold(writer, case, amount=15_000_000)
    await _decide(owner, case)
    await _make_risky(owner, case)  # the facts change after the approval

    result = await _execute(writer, case)
    again = await _execute(writer, case)

    action = await _action(owner, case)
    assert not result.ok and result.status == ActionStatus.BLOCKED
    assert result.error == actions.BLOCKED_AT_APPROVAL
    assert not again.ok and again.status == ActionStatus.BLOCKED
    assert action.risk_score is not None and action.risk_score > 70
    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 100


async def test_higher_refund_count_alone_does_not_refuse_an_approved_refund(
    owner: Sessions, writer: Sessions
) -> None:
    held, other = await _same_customer_cases(owner)
    await _hold(writer, held)
    before = (await _action(owner, held)).risk_breakdown
    await _cleared(writer, _params(other))
    assert (await _refund(writer, _params(other, dry_run=False))).ok
    await _decide(owner, held)

    result = await _execute(writer, held)

    after = (await _action(owner, held)).risk_breakdown
    assert result.ok
    assert before is not None and after is not None
    key = "scored_refunds_and_reships_last_30_days"
    assert after[key] == before[key] + 1


async def test_payment_changed_after_approval_is_not_refunded(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _hold(writer, case, amount=case.amount_paise)
    await _decide(owner, case)
    async with owner() as session:
        await session.execute(
            update(Payment).where(Payment.id == case.payment_id).values(refunded_amount_paise=1)
        )
        await session.commit()

    result = await _execute(writer, case)

    assert not result.ok and result.error == refunds.EXCEEDS_REFUNDABLE
    assert (await _action(owner, case)).status == ActionStatus.FAILED
    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 1
    assert not (await _execute(writer, case)).ok


async def test_action_without_a_decision_is_not_executed(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _hold(writer, case)

    with pytest.raises(ToolError):
        await _execute(writer, case)
    # Even with the status set, a missing approvals row refuses.
    async with owner() as session:
        await session.execute(
            update(Action).where(Action.idempotency_key == _key(case)).values(status="approved")
        )
        await session.commit()
    with pytest.raises(ToolError):
        await _execute(writer, case)

    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 0


async def test_rejected_decision_is_not_executed(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _hold(writer, case)
    # Status and decision disagree: the decision wins.
    await _decide(owner, case, ApprovalDecision.REJECTED, status=ActionStatus.APPROVED)

    with pytest.raises(ToolError):
        await _execute(writer, case)


async def test_unknown_key_is_refused(writer: Sessions) -> None:
    async with writer() as session:
        with pytest.raises(ToolError):
            await actions.execute_approved_action(session, "nope", now=ANCHOR, auto_cap_paise=1)
    async with writer() as session:
        with pytest.raises(ToolError):
            await actions.undo_action(
                session, UndoInput(idempotency_key="nope", requested_by="x"), now=ANCHOR
            )


async def test_automatic_and_approved_refunds_race_for_one_customer(
    owner: Sessions, writer: Sessions
) -> None:
    """The approved one always runs, re-scored. The automatic one runs only if it was first."""
    held, auto = await _same_customer_cases(owner)
    await _hold(writer, held)
    await _decide(owner, held)
    await _cleared(writer, _params(auto))
    scored = (await _action(owner, auto)).risk_breakdown
    assert scored is not None
    count = scored["scored_refunds_and_reships_last_30_days"]

    approved, automatic = await asyncio.wait_for(
        asyncio.gather(_execute(writer, held), _refund(writer, _params(auto, dry_run=False))),
        timeout=10,
    )

    assert approved.ok
    assert (await _payment(owner, held.payment_id)).refunded_amount_paise == 500
    breakdown = (await _action(owner, held)).risk_breakdown
    assert breakdown is not None
    if automatic.ok:
        assert breakdown["scored_refunds_and_reships_last_30_days"] == count + 1
        assert (await _payment(owner, auto.payment_id)).refunded_amount_paise == 500
    else:
        assert automatic.error == actions.REFUND_COUNT_CHANGED
        assert breakdown["scored_refunds_and_reships_last_30_days"] == count
        assert (await _payment(owner, auto.payment_id)).refunded_amount_paise == 0


@pytest.mark.parametrize("path", ["execute", "undo"])
async def test_customer_is_locked_before_the_action(
    owner: Sessions, writer: Sessions, case: PaymentCase, path: str
) -> None:
    await _hold(writer, case)
    await _decide(owner, case)
    call: Callable[[Sessions, PaymentCase], Awaitable[Any]] = _execute
    if path == "undo":
        await _execute(writer, case)
        call = _undo

    async with writer() as holder:
        await actions.lock_customer(holder, case.customer_id)
        waiting = asyncio.ensure_future(call(writer, case))
        await asyncio.sleep(0.3)
        assert not waiting.done()
        assert await _action_row_is_free(owner, _key(case))
        await holder.commit()

    assert (await asyncio.wait_for(waiting, timeout=10)).ok


# --- undo_action -----------------------------------------------------------------------------


async def _executed(owner: Sessions, writer: Sessions, case: PaymentCase) -> None:
    await _cleared(writer, _params(case))
    assert (await _refund(writer, _params(case, dry_run=False))).ok


def _refund_columns(payment: Payment) -> tuple[Any, ...]:
    return payment.refunded_amount_paise, payment.refunded_at, payment.status


async def test_undo_restores_the_original_values_and_is_audited(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    before = _refund_columns(await _payment(owner, case.payment_id))
    await _executed(owner, writer, case)
    assert _refund_columns(await _payment(owner, case.payment_id)) != before

    result = await _undo(writer, case)

    action = await _action(owner, case)
    assert result.ok and result.status == ActionStatus.UNDONE and not result.replayed
    assert _refund_columns(await _payment(owner, case.payment_id)) == before
    assert action.status == ActionStatus.UNDONE and action.undone_at == ANCHOR
    [audit] = await _actions_for(owner, f"undo:{action.id}")
    assert (audit.tool, audit.status, audit.run_id) == ("undo_refund", "executed", case.run_id)
    assert audit.executed_at == ANCHOR
    assert audit.params == {
        "action_id": str(action.id),
        "customer_id": str(case.customer_id),
        "payment_id": str(case.payment_id),
        "amount_paise": 500,
        "requested_by_unverified": "asha",
    }


async def test_undo_restores_an_earlier_partial_refund(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    async with owner() as session:
        await session.execute(
            update(Payment)
            .where(Payment.id == case.payment_id)
            .values(
                refunded_amount_paise=100,
                refunded_at=ANCHOR.replace(year=2025),
                status=PaymentStatus.PARTIALLY_REFUNDED.value,
            )
        )
        await session.commit()
    before = _refund_columns(await _payment(owner, case.payment_id))
    await _executed(owner, writer, case)

    assert (await _undo(writer, case)).ok

    assert _refund_columns(await _payment(owner, case.payment_id)) == before


async def test_concurrent_undos_reverse_once(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _executed(owner, writer, case)

    results = await asyncio.gather(*(_undo(writer, case) for _ in range(4)))

    assert all(r.ok for r in results)
    assert sorted(r.replayed for r in results) == [False, True, True, True]
    action = await _action(owner, case)
    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 0
    assert len(await _actions_for(owner, f"undo:{action.id}")) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"refunded_amount_paise": 600},
        {"refunded_at": ANCHOR.replace(year=2027)},
        {"status": PaymentStatus.FAILED.value},
    ],
)
async def test_undo_is_refused_when_the_payment_changed(
    owner: Sessions, writer: Sessions, case: PaymentCase, change: dict[str, Any]
) -> None:
    await _executed(owner, writer, case)
    async with owner() as session:
        await session.execute(update(Payment).where(Payment.id == case.payment_id).values(**change))
        await session.commit()
    before = _refund_columns(await _payment(owner, case.payment_id))

    result = await _undo(writer, case)

    action = await _action(owner, case)
    assert not result.ok and result.error == refunds.PAYMENT_CHANGED
    assert _refund_columns(await _payment(owner, case.payment_id)) == before
    assert action.status == ActionStatus.EXECUTED and action.undone_at is None
    assert await _actions_for(owner, f"undo:{action.id}") == []


async def test_undo_needs_an_executed_refund(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _hold(writer, case)

    with pytest.raises(ToolError):
        await _undo(writer, case)


async def test_undone_refund_cannot_be_executed_again(
    owner: Sessions, writer: Sessions, case: PaymentCase
) -> None:
    await _hold(writer, case)
    await _decide(owner, case)
    await _execute(writer, case)
    await _undo(writer, case)

    with pytest.raises(ToolError):
        await _execute(writer, case)
    with pytest.raises(ToolError):
        await _refund(writer, _params(case, dry_run=False), NO_CAP)

    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 0


# --- writer role -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "statement",
    [
        "SELECT email FROM customers",
        "SELECT name FROM customers",
        "UPDATE customers SET plan = 'pro'",
        "SELECT reviewer FROM approvals",
        "UPDATE approvals SET decision = 'approved'",
        "DELETE FROM approvals",
        "INSERT INTO approvals (action_id, reviewer, decision, decided_at) "
        "VALUES (gen_random_uuid(), 'x', 'approved', now())",
    ],
)
async def test_writer_role_gets_only_the_columns_it_needs(
    write_engine: AsyncEngine, statement: str
) -> None:
    async with async_sessionmaker(write_engine)() as session:
        with pytest.raises(DBAPIError, match="permission denied"):
            await session.execute(text(statement))
