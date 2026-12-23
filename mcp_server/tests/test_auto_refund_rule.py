"""Only a confirmed duplicate charge is refunded without a person. Real database, writer role.

test_refunds.py and test_approved_refunds.py switch this rule off to test the others.
"""

import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from test_refunds import (
    PaymentCase,
    _actions_for,
    _new_run,
    _params,
    _payment,
    _record_risk,
    _refund,
)

from app.models.business import Order, Payment
from app.models.enums import ActionStatus
from app.models.support import Action
from seed.data import ANCHOR, DEMO_CUSTOMERS
from tests.db import migrate, seed, temporary_database
from ticketpilot_mcp import actions
from ticketpilot_mcp.db import create_write_engine

pytestmark = pytest.mark.anyio

Sessions = async_sessionmaker[AsyncSession]
AMOUNT = 1000
CUSTOMER = next(d.id for d in DEMO_CUSTOMERS if d.key == "pro_cancel")


@pytest.fixture(scope="module")
def rule_db_url() -> Iterator[str]:
    with temporary_database() as url:
        migrate(url)
        seed(url)
        yield url


@pytest.fixture
async def owner(rule_db_url: str) -> AsyncIterator[Sessions]:
    engine = create_async_engine(rule_db_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
async def writer(rule_db_url: str) -> AsyncIterator[Sessions]:
    engine = create_write_engine(rule_db_url)
    yield async_sessionmaker(engine)
    await engine.dispose()


def _charge(**overrides: Any) -> dict[str, Any]:
    return {"amount_paise": AMOUNT, "status": "succeeded", "refunded_amount_paise": 0} | overrides


async def _order_with(owner: Sessions, *charges: dict[str, Any]) -> list[PaymentCase]:
    """A new order with these payments. The first one is the one a test refunds."""
    async with owner() as session:
        template = (
            await session.scalars(select(Order).where(Order.customer_id == CUSTOMER).limit(1))
        ).one()
        order = Order(
            customer_id=CUSTOMER,
            status=template.status,
            items=template.items,
            amount_paise=AMOUNT,
            created_at=ANCHOR,
        )
        session.add(order)
        await session.flush()
        payments = [
            Payment(order_id=order.id, gateway_ref=f"pay_{uuid.uuid4().hex[:16]}", **charge)
            for charge in charges
        ]
        session.add_all(payments)
        await session.flush()
        ids = [p.id for p in payments]
        run_id = await _new_run(session, CUSTOMER)
        return [PaymentCase(CUSTOMER, payment_id, AMOUNT, run_id) for payment_id in ids]


async def test_a_duplicate_charge_is_refunded_automatically(
    owner: Sessions, writer: Sessions
) -> None:
    case, other = await _order_with(owner, _charge(), _charge())
    params = _params(case, amount_paise=AMOUNT)

    dry = await _refund(writer, params)
    await _record_risk(writer, params)
    result = await _refund(writer, _params(case, amount_paise=AMOUNT, dry_run=False))

    assert dry.confirmed_duplicate is True
    assert result.ok and result.status == ActionStatus.EXECUTED
    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == AMOUNT
    assert (await _payment(owner, other.payment_id)).refunded_amount_paise == 0


NOT_DUPLICATES = {
    "only charge": ([_charge()], AMOUNT),
    "second charge failed": ([_charge(), _charge(status="failed")], AMOUNT),
    "second charge pending": ([_charge(), _charge(status="pending")], AMOUNT),
    "duplicate already refunded": (
        [_charge(), _charge(status="refunded", refunded_amount_paise=AMOUNT)],
        AMOUNT,
    ),
    "duplicate partly refunded": (
        [_charge(), _charge(status="partially_refunded", refunded_amount_paise=1)],
        AMOUNT,
    ),
    "this one partly refunded": (
        [_charge(status="partially_refunded", refunded_amount_paise=1), _charge()],
        AMOUNT - 1,
    ),
    "different amounts": ([_charge(), _charge(amount_paise=AMOUNT + 1)], AMOUNT),
    "only part of the charge": ([_charge(), _charge()], AMOUNT - 1),
}


@pytest.mark.parametrize(("charges", "amount"), NOT_DUPLICATES.values(), ids=NOT_DUPLICATES.keys())
async def test_any_other_refund_cannot_be_routed_auto(
    owner: Sessions, writer: Sessions, charges: list[dict[str, Any]], amount: int
) -> None:
    case = (await _order_with(owner, *charges))[0]
    before = (await _payment(owner, case.payment_id)).refunded_amount_paise
    params = _params(case, amount_paise=amount)

    dry = await _refund(writer, params)

    assert dry.ok and dry.confirmed_duplicate is False
    with pytest.raises(ToolError, match="duplicate"):
        await _record_risk(writer, params, route="auto")
    await _record_risk(writer, params, route="approval")  # a person may still approve it
    with pytest.raises(ToolError, match="not cleared"):
        await _refund(writer, _params(case, amount_paise=amount, dry_run=False))
    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == before


async def test_an_order_paid_in_two_equal_parts_is_not_a_duplicate(
    owner: Sessions, writer: Sessions
) -> None:
    half = AMOUNT // 2
    case, _ = await _order_with(owner, _charge(amount_paise=half), _charge(amount_paise=half))

    assert (await _refund(writer, _params(case, amount_paise=half))).confirmed_duplicate is False


async def test_a_second_duplicate_is_confirmed_until_the_order_is_paid_once(
    owner: Sessions, writer: Sessions
) -> None:
    case, *_ = await _order_with(
        owner, _charge(), _charge(), _charge(status="refunded", refunded_amount_paise=AMOUNT)
    )

    assert (await _refund(writer, _params(case, amount_paise=AMOUNT))).confirmed_duplicate is True


async def test_the_same_charge_on_another_order_is_not_a_duplicate(
    owner: Sessions, writer: Sessions
) -> None:
    [case] = await _order_with(owner, _charge())
    await _order_with(owner, _charge())

    assert (await _refund(writer, _params(case, amount_paise=AMOUNT))).confirmed_duplicate is False


async def test_execution_checks_again_that_the_other_charge_still_stands(
    owner: Sessions, writer: Sessions
) -> None:
    case, other = await _order_with(owner, _charge(), _charge())
    params = _params(case, amount_paise=AMOUNT)
    await _refund(writer, params)
    await _record_risk(writer, params)
    async with owner() as session:  # no refunded_at: the refund recount alone would miss it
        await session.execute(
            update(Payment)
            .where(Payment.id == other.payment_id)
            .values(status="refunded", refunded_amount_paise=AMOUNT)
        )
        await session.commit()

    result = await _refund(writer, _params(case, amount_paise=AMOUNT, dry_run=False))

    assert not result.ok and result.error == actions.NOT_DUPLICATE_ANYMORE
    [row] = await _actions_for(owner, params.idempotency_key)
    assert row.status == ActionStatus.FAILED
    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 0


async def test_a_replayed_dry_run_keeps_the_answer(owner: Sessions, writer: Sessions) -> None:
    case, _ = await _order_with(owner, _charge(), _charge())
    params = _params(case, amount_paise=AMOUNT)
    await _refund(writer, params)

    again = await _refund(writer, params)

    assert again.replayed and again.confirmed_duplicate is True


async def test_a_refused_dry_run_says_nothing_about_duplicates(writer: Sessions) -> None:
    unknown = PaymentCase(CUSTOMER, uuid.uuid4(), AMOUNT, uuid.uuid4())
    # The run row does not exist, so only the check itself is called.
    async with writer() as session:
        payment = await actions._owned_payment(
            session, unknown.customer_id, unknown.payment_id, lock=False
        )
        assert await actions._is_confirmed_duplicate(session, payment, AMOUNT) is False


@pytest.mark.parametrize("decision", [ActionStatus.UNDONE, ActionStatus.REJECTED])
@pytest.mark.parametrize("retried", ["same charge", "other charge of the pair"])
async def test_a_refund_a_person_undid_or_rejected_is_not_made_again_automatically(
    owner: Sessions, writer: Sessions, decision: ActionStatus, retried: str
) -> None:
    case, other = await _order_with(owner, _charge(), _charge())
    params = _params(case, amount_paise=AMOUNT)
    await _refund(writer, params)
    if decision == ActionStatus.UNDONE:
        await _record_risk(writer, params)
        await _refund(writer, _params(case, amount_paise=AMOUNT, dry_run=False))
        undo = actions.UndoRefundInput(
            idempotency_key=params.idempotency_key, requested_by="a person"
        )
        async with writer() as session:
            assert (await actions.undo_refund(session, undo, now=ANCHOR)).ok
    else:
        async with owner() as session:
            await session.execute(
                update(Action)
                .where(Action.idempotency_key == params.idempotency_key)
                .values(status=ActionStatus.REJECTED.value)
            )
            await session.commit()

    async with owner() as session:
        run_id = await _new_run(session, CUSTOMER)  # the customer writes in again
    target = case if retried == "same charge" else other
    again = _params(replace(target, run_id=run_id), amount_paise=AMOUNT)
    dry = await _refund(writer, again)

    assert dry.ok and dry.confirmed_duplicate is False  # a person can still approve it
    with pytest.raises(ToolError, match=actions.AUTO_NEEDS_DUPLICATE):
        await _record_risk(writer, again)
    assert (await _payment(owner, target.payment_id)).refunded_amount_paise == 0
