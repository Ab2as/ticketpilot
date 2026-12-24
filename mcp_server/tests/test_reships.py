"""reship_order: its rules, the ban on refunding and reshipping one order, undo and approval.

Real database, writer role. The steps shared with refunds (idempotency, risk gate, audit) are
tested in depth in test_refunds.py; here only that a reship goes through them. Every test makes its
own customer, so 30-day counts and customer locks do not mix.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Iterator
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from test_approved_refunds import _decide
from test_refunds import PaymentCase, _actions_for, _new_run, _payment, _record_risk
from test_refunds import _params as _refund_params
from test_refunds import _refund as _run_refund

from app.models.business import Customer, Order, Payment, Shipment
from app.models.enums import ActionStatus, ApprovalDecision, ShipmentStatus
from app.models.support import Action
from seed.data import ANCHOR
from tests.db import migrate, temporary_database
from ticketpilot_mcp import actions, refunds, repository, reships
from ticketpilot_mcp.actions import UndoInput, UndoResultOut
from ticketpilot_mcp.db import create_write_engine
from ticketpilot_mcp.reships import RESHIP, ReshipOrderInput, ReshipResultOut
from ticketpilot_mcp.schemas import GetCustomerInput, GetOrdersInput, GetShipmentInput

pytestmark = pytest.mark.anyio

Sessions = async_sessionmaker[AsyncSession]
CAP = 200_000
AMOUNT = 1000


@pytest.fixture(scope="module")
def reship_db_url() -> Iterator[str]:
    with temporary_database() as url:
        migrate(url)
        yield url


@pytest.fixture
async def owner(reship_db_url: str) -> AsyncIterator[Sessions]:
    engine = create_async_engine(reship_db_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
async def writer(reship_db_url: str) -> AsyncIterator[Sessions]:
    engine = create_write_engine(reship_db_url)
    yield async_sessionmaker(engine)
    await engine.dispose()


@dataclass(frozen=True)
class OrderCase:
    customer_id: uuid.UUID
    order_id: uuid.UUID
    # charges > 1: the same charge again, so the first one is a confirmed duplicate.
    payment_id: uuid.UUID
    run_id: uuid.UUID

    @property
    def key(self) -> str:
        return f"{self.run_id}:0"


async def _order(
    owner: Sessions,
    shipment: str | None = "lost",
    *,
    amount: int = AMOUNT,
    status: str = "shipped",
    charges: int = 1,
    customer_id: uuid.UUID | None = None,
    placed: datetime = ANCHOR - timedelta(days=60),
) -> OrderCase:
    async with owner() as session:
        if customer_id is None:
            customer = Customer(
                name="T",
                email=f"{uuid.uuid4().hex}@example.com",
                plan="pro",
                lifetime_value_paise=10**9,
            )
            session.add(customer)
            await session.flush()
            customer_id = customer.id
        order = Order(
            customer_id=customer_id,
            status=status,
            items=[],
            amount_paise=amount,
            created_at=placed,
        )
        session.add(order)
        await session.flush()
        payments = [
            Payment(
                order_id=order.id,
                amount_paise=amount,
                status="succeeded",
                gateway_ref=uuid.uuid4().hex,
            )
            for _ in range(charges)
        ]
        session.add_all(payments)
        if shipment is not None:
            session.add(
                Shipment(
                    order_id=order.id,
                    carrier="Ekart",
                    status=shipment,
                    created_at=ANCHOR - timedelta(days=10),
                )
            )
        await session.flush()
        order_id = order.id
        payment_id = payments[0].id if payments else uuid.uuid4()
        run_id = await _new_run(session, customer_id)
    return OrderCase(customer_id, order_id, payment_id, run_id)


async def _again(owner: Sessions, case: OrderCase) -> OrderCase:
    """The same order in a new run, as when the customer writes in again."""
    async with owner() as session:
        return replace(case, run_id=await _new_run(session, case.customer_id))


def _params(case: OrderCase, **overrides: Any) -> ReshipOrderInput:
    fields: dict[str, Any] = {
        "customer_id": case.customer_id,
        "run_id": case.run_id,
        "idempotency_key": case.key,
        "order_id": case.order_id,
        "reason": "Lost by the carrier",
        "dry_run": True,
    }
    return ReshipOrderInput(**(fields | overrides))


async def _finish(owner: Sessions, case: OrderCase) -> None:
    """The order has arrived, so it is no longer one the customer may be asking about."""
    async with owner() as session:
        await session.execute(
            update(Order).where(Order.id == case.order_id).values(status="delivered")
        )
        await session.commit()


async def _call(
    writer: Sessions, case: OrderCase, *, dry_run: bool, now: datetime = ANCHOR
) -> ReshipResultOut:
    async with writer() as session:
        return await actions.run_action(
            session, RESHIP, _params(case, dry_run=dry_run), now=now, auto_cap_paise=CAP
        )


async def _score(writer: Sessions, case: OrderCase, route: str = "auto", cap: int = CAP) -> None:
    params: Any = _params(case)
    await _record_risk(writer, params, route=route, score=20 if route == "auto" else 40, cap=cap)


async def _reship(writer: Sessions, case: OrderCase, now: datetime = ANCHOR) -> ReshipResultOut:
    """Dry run, score as automatic, execute."""
    assert (await _call(writer, case, dry_run=True)).ok
    await _score(writer, case)
    return await _call(writer, case, dry_run=False, now=now)


async def _approve(owner: Sessions, case: OrderCase, edited: dict[str, Any] | None = None) -> None:
    decision = ApprovalDecision.EDITED if edited else ApprovalDecision.APPROVED
    await _decide(owner, case, decision, edited)  # type: ignore[arg-type]


async def _held(owner: Sessions, writer: Sessions, case: OrderCase) -> None:
    """Dry run, hold for approval, approve; not executed yet."""
    assert (await _call(writer, case, dry_run=True)).ok
    await _score(writer, case, route="approval")
    await _approve(owner, case)


async def _execute_approved(writer: Sessions, case: OrderCase) -> Any:
    async with writer() as session:
        return await actions.execute_approved_action(
            session, case.key, now=ANCHOR, auto_cap_paise=CAP
        )


async def _undo(writer: Sessions, case: OrderCase) -> UndoResultOut:
    async with writer() as session:
        undo = UndoInput(idempotency_key=case.key, requested_by="asha")
        return await actions.undo_action(session, undo, now=ANCHOR)


async def _shipments(owner: Sessions, case: OrderCase) -> list[Shipment]:
    """The original first, then reshipments."""
    async with owner() as session:
        rows = await session.scalars(
            select(Shipment)
            .where(Shipment.order_id == case.order_id)
            .order_by(Shipment.is_reshipment, Shipment.created_at)
        )
        return list(rows)


async def _set_shipment(
    owner: Sessions, case: OrderCase, status: str, reship: bool = False
) -> None:
    async with owner() as session:
        await session.execute(
            update(Shipment)
            .where(Shipment.order_id == case.order_id, Shipment.is_reshipment.is_(reship))
            .values(status=status)
        )
        await session.commit()


def _as_payment(case: OrderCase) -> PaymentCase:
    return PaymentCase(case.customer_id, case.payment_id, AMOUNT, case.run_id)


async def _refund(writer: Sessions, case: OrderCase, *, dry_run: bool) -> refunds.RefundResultOut:
    params = _refund_params(_as_payment(case), amount_paise=AMOUNT, dry_run=dry_run)
    return await _run_refund(writer, params, CAP)


async def _score_refund(writer: Sessions, case: OrderCase, route: str = "auto") -> None:
    params = _refund_params(_as_payment(case), amount_paise=AMOUNT)
    await _record_risk(writer, params, route=route, score=20 if route == "auto" else 40, cap=CAP)


async def _status(owner: Sessions, case: OrderCase) -> str:
    [action] = await _actions_for(owner, case.key)
    return action.status


# --- the reship itself -----------------------------------------------------------------------


async def test_a_lost_order_within_the_cap_is_reshipped_automatically(
    owner: Sessions, writer: Sessions
) -> None:
    case = await _order(owner, amount=CAP)

    dry = await _call(writer, case, dry_run=True)
    assert len(await _shipments(owner, case)) == 1  # a dry run changes nothing
    await _score(writer, case)
    result = await _call(writer, case, dry_run=False)

    assert dry.ok and dry.confirmed_lost is True and dry.amount_paise == CAP
    assert result.ok and result.status == ActionStatus.EXECUTED
    original, new = await _shipments(owner, case)
    assert (original.status, original.is_reshipment) == ("lost", False)
    assert (new.id, new.status, new.carrier) == (result.reshipment_id, "label_created", "Ekart")
    assert (new.created_at, new.last_event_at) == (ANCHOR, None)
    assert (await _payment(owner, case.payment_id)).refunded_amount_paise == 0
    [action] = await _actions_for(owner, case.key)
    assert (action.tool, action.executed_at) == ("reship_order", ANCHOR)
    assert action.params["order_id"] == str(case.order_id)
    assert action.params["amount_paise"] == CAP  # from the order, never from the caller
    assert action.undo_payload is not None
    assert action.undo_payload["shipment_id"] == str(new.id)


@pytest.mark.parametrize("cap", ["at scoring", "at execution"])
async def test_a_lost_order_above_the_cap_needs_a_person(
    owner: Sessions, writer: Sessions, cap: str
) -> None:
    case = await _order(owner, amount=CAP + 1)
    dry = await _call(writer, case, dry_run=True)
    assert dry.ok  # held, not refused
    if cap == "at scoring":
        with pytest.raises(ToolError, match=actions.AUTO_ABOVE_CAP):
            await _score(writer, case)
    else:
        await _score(writer, case, cap=CAP + 1)
        with pytest.raises(ToolError, match="not cleared"):
            await _call(writer, case, dry_run=False)
    assert len(await _shipments(owner, case)) == 1


async def test_a_delayed_order_is_never_automatic(owner: Sessions, writer: Sessions) -> None:
    case = await _order(owner, "delayed")

    dry = await _call(writer, case, dry_run=True)

    assert dry.ok and dry.confirmed_lost is False
    with pytest.raises(ToolError, match=reships.AUTO_NEEDS_LOST):
        await _score(writer, case)


@pytest.mark.parametrize(
    "shipment",
    [None, *(s.value for s in ShipmentStatus if s not in ("lost", "delayed"))],
)
async def test_any_other_shipment_status_is_refused(
    owner: Sessions, writer: Sessions, shipment: str | None
) -> None:
    case = await _order(owner, shipment)

    dry = await _call(writer, case, dry_run=True)

    assert not dry.ok and dry.error == reships.NOT_LOST_OR_DELAYED
    assert dry.handover_reason is None
    with pytest.raises(ToolError):
        await _call(writer, case, dry_run=False)
    assert await _status(owner, case) == ActionStatus.FAILED


@pytest.mark.parametrize("status", ["pending", "paid", "delivered", "cancelled", "returned"])
async def test_an_order_that_is_not_on_its_way_is_refused(
    owner: Sessions, writer: Sessions, status: str
) -> None:
    dry = await _call(writer, await _order(owner, status=status), dry_run=True)

    assert not dry.ok and dry.error == reships.ORDER_NOT_SHIPPED


async def test_another_customers_order_looks_like_a_missing_one(
    owner: Sessions, writer: Sessions
) -> None:
    mine, theirs = await _order(owner), await _order(owner)

    foreign = await _call(writer, replace(mine, order_id=theirs.order_id), dry_run=True)
    mine = await _again(owner, mine)
    missing = await _call(writer, replace(mine, order_id=uuid.uuid4()), dry_run=True)

    assert not foreign.ok
    assert foreign.error == missing.error == repository.ORDER_NOT_FOUND
    assert foreign.amount_paise is None


@pytest.mark.parametrize("now_status", ["delivered", "delayed"])
async def test_automatic_execution_checks_the_shipment_again(
    owner: Sessions, writer: Sessions, now_status: str
) -> None:
    case = await _order(owner)
    await _call(writer, case, dry_run=True)
    await _score(writer, case)
    await _set_shipment(owner, case, now_status)

    result = await _call(writer, case, dry_run=False)

    assert not result.ok and result.status == ActionStatus.FAILED
    assert len(await _shipments(owner, case)) == 1


async def test_concurrent_executions_of_one_key_reship_once(
    owner: Sessions, writer: Sessions
) -> None:
    case = await _order(owner)
    await _call(writer, case, dry_run=True)
    await _score(writer, case)

    results = await asyncio.gather(*(_call(writer, case, dry_run=False) for _ in range(5)))

    assert all(r.ok for r in results)
    assert sorted(r.replayed for r in results) == [False, True, True, True, True]
    assert len({r.reshipment_id for r in results}) == 1
    assert len(await _shipments(owner, case)) == 2


# --- one reship per order, never with a refund ------------------------------------------------


async def test_a_second_reship_of_the_order_goes_to_a_person(
    owner: Sessions, writer: Sessions
) -> None:
    case = await _order(owner)
    await _reship(writer, case)
    await _set_shipment(owner, case, "lost", reship=True)  # the replacement got lost too

    again = await _call(writer, await _again(owner, case), dry_run=True)

    assert not again.ok and again.error == reships.ORDER_RESHIPPED
    assert again.handover_reason == "order_already_reshipped"


async def test_a_refunded_order_is_not_reshipped(owner: Sessions, writer: Sessions) -> None:
    """Also when only the duplicate charge was refunded."""
    case = await _order(owner, charges=2)
    await _refund(writer, case, dry_run=True)
    await _score_refund(writer, case)
    assert (await _refund(writer, case, dry_run=False)).ok

    dry = await _call(writer, await _again(owner, case), dry_run=True)

    assert not dry.ok and dry.error == reships.ORDER_REFUNDED
    assert dry.handover_reason == "order_already_refunded"


async def test_a_reshipped_order_is_not_refunded(owner: Sessions, writer: Sessions) -> None:
    case = await _order(owner, charges=2)
    assert (await _reship(writer, case)).ok

    dry = await _refund(writer, await _again(owner, case), dry_run=True)

    assert not dry.ok and dry.error == reships.ORDER_RESHIPPED
    assert dry.handover_reason == "order_already_reshipped"


async def _race(*calls: Awaitable[Any]) -> list[Any]:
    return list(await asyncio.wait_for(asyncio.gather(*calls), timeout=10))


async def _assert_exactly_one(owner: Sessions, case: OrderCase, results: list[Any]) -> None:
    refunded = (await _payment(owner, case.payment_id)).refunded_amount_paise > 0
    reshipped = len(await _shipments(owner, case)) == 2
    assert sorted(r.ok for r in results) == [False, True]
    assert [refunded, reshipped] == [r.ok for r in results]


@pytest.mark.parametrize("attempt", range(4))
async def test_automatic_refund_and_reship_race_for_one_order(
    owner: Sessions, writer: Sessions, attempt: int
) -> None:
    case = await _order(owner, charges=2)
    other = await _again(owner, case)
    assert (await _refund(writer, case, dry_run=True)).confirmed_duplicate
    assert (await _call(writer, other, dry_run=True)).confirmed_lost
    await _score_refund(writer, case)
    await _score(writer, other)

    calls = [_refund(writer, case, dry_run=False), _call(writer, other, dry_run=False)]
    order = [0, 1] if attempt % 2 else [1, 0]
    done = await _race(*(calls[i] for i in order))

    results = [done[order.index(0)], done[order.index(1)]]
    await _assert_exactly_one(owner, case, results)
    # The rule names itself, although the 30-day count has changed too.
    [loser] = [r for r in results if not r.ok]
    assert loser.handover_reason in ("order_already_reshipped", "order_already_refunded")


@pytest.mark.parametrize("attempt", range(4))
async def test_approved_refund_and_reship_race_for_one_order(
    owner: Sessions, writer: Sessions, attempt: int
) -> None:
    """The recount does not refuse approved actions, so only the rule itself decides here."""
    case = await _order(owner)
    other = await _again(owner, case)
    assert (await _refund(writer, case, dry_run=True)).ok
    await _score_refund(writer, case, route="approval")
    await _approve(owner, case)
    await _held(owner, writer, other)

    order = [case, other] if attempt % 2 else [other, case]
    done = await _race(*(_execute_approved(writer, c) for c in order))

    results = [done[order.index(case)], done[order.index(other)]]
    await _assert_exactly_one(owner, case, results)
    [loser] = [r for r in results if not r.ok]
    assert loser.error in (reships.ORDER_RESHIPPED, reships.ORDER_REFUNDED)
    assert loser.handover_reason in ("order_already_reshipped", "order_already_refunded")


async def test_the_database_allows_one_active_reshipment_per_order(owner: Sessions) -> None:
    """The backstop below the lock. Undone reshipments do not count."""
    case = await _order(owner)

    def add(session: AsyncSession, status: str) -> None:
        session.add(
            Shipment(order_id=case.order_id, carrier="x", status=status, is_reshipment=True)
        )

    async with owner() as session:
        add(session, "cancelled")
        add(session, "cancelled")
        add(session, "label_created")
        await session.commit()
        add(session, "delivered")
        with pytest.raises(IntegrityError, match="uq_shipments_active_reshipment"):
            await session.commit()


# --- other orders the customer may mean -------------------------------------------------------


async def _reships_automatically(writer: Sessions, case: OrderCase) -> bool:
    """Whether the lost order may run without a person; checks that both places agree."""
    dry = await _call(writer, case, dry_run=True)
    assert dry.ok and dry.confirmed_lost is True  # a person can approve it either way
    if dry.has_other_orders:
        with pytest.raises(ToolError, match=reships.AUTO_NEEDS_LOST):
            await _score(writer, case)
        return False
    await _score(writer, case)
    return True


@pytest.mark.parametrize(
    ("status", "age", "automatic"),
    [
        *((s, timedelta(days=300), False) for s in ("pending", "paid", "shipped")),
        *((s, timedelta(days=31), True) for s in ("delivered", "cancelled", "returned")),
        # The edge of the 30 days, on the clock that risk scoring uses.
        ("delivered", timedelta(days=30, microseconds=1), True),
        ("delivered", timedelta(days=30), False),
        ("delivered", timedelta(0), False),
        ("delivered", timedelta(days=-20), False),  # after a pinned clock: recent
    ],
)
async def test_another_open_or_recent_order_needs_a_person(
    owner: Sessions, writer: Sessions, status: str, age: timedelta, automatic: bool
) -> None:
    case = await _order(owner)
    await _order(owner, None, status=status, customer_id=case.customer_id, placed=ANCHOR - age)

    assert await _reships_automatically(writer, case) is automatic


async def test_the_lost_order_itself_and_other_customers_do_not_count(
    owner: Sessions, writer: Sessions
) -> None:
    await _order(owner, placed=ANCHOR)
    case = await _order(owner, placed=ANCHOR)

    assert await _reships_automatically(writer, case)


async def test_an_order_placed_after_scoring_stops_the_automatic_reship(
    owner: Sessions, writer: Sessions
) -> None:
    case = await _order(owner)
    assert await _reships_automatically(writer, case)
    await _order(owner, None, status="paid", customer_id=case.customer_id, placed=ANCHOR)

    result = await _call(writer, case, dry_run=False)

    assert not result.ok and result.error == reships.NO_LONGER_AUTO
    assert await _status(owner, case) == ActionStatus.FAILED
    assert len(await _shipments(owner, case)) == 1


async def test_a_person_can_approve_a_reship_beside_another_order(
    owner: Sessions, writer: Sessions
) -> None:
    case = await _order(owner)
    await _order(owner, "in_transit", customer_id=case.customer_id)
    await _held(owner, writer, case)

    assert (await _execute_approved(writer, case)).ok

    [action] = await _actions_for(owner, case.key)
    assert action.risk_breakdown is not None
    assert action.risk_breakdown["route_reasons"] == ["customer_has_other_orders"]


# --- get_orders: fully_refunded --------------------------------------------------------------


@pytest.mark.parametrize(
    ("payments", "expected"),
    [
        ([], False),
        ([("succeeded", 0)], False),
        ([("partially_refunded", 400)], False),
        ([("refunded", AMOUNT)], True),
        # A duplicate charge given back: the customer still paid once for the lost order.
        ([("succeeded", 0), ("refunded", AMOUNT)], False),
        ([("refunded", AMOUNT), ("refunded", AMOUNT)], True),
        # Money that was never taken does not count.
        ([("refunded", AMOUNT), ("failed", 0)], True),
        ([("refunded", AMOUNT), ("pending", 0)], True),
        ([("failed", 0)], False),
    ],
)
async def test_fully_refunded_means_everything_paid_was_returned(
    owner: Sessions, payments: list[tuple[str, int]], expected: bool
) -> None:
    case = await _order(owner, charges=0)
    other = await _order(owner, charges=0, customer_id=case.customer_id)
    async with owner() as session:
        # A free order: nothing was paid, so nothing can have been returned.
        session.add(
            Payment(
                order_id=other.order_id,
                amount_paise=0,
                status="succeeded",
                gateway_ref=uuid.uuid4().hex,
            )
        )
        for status, refunded in payments:
            session.add(
                Payment(
                    order_id=case.order_id,
                    amount_paise=AMOUNT,
                    status=status,
                    refunded_amount_paise=refunded,
                    refunded_at=ANCHOR if refunded else None,
                    gateway_ref=uuid.uuid4().hex,
                )
            )
        await session.commit()
        shown = await repository.get_orders(session, GetOrdersInput(customer_id=case.customer_id))

    assert {o.id: o.fully_refunded for o in shown.orders} == {
        case.order_id: expected,
        other.order_id: False,
    }


# --- the 30-day history ----------------------------------------------------------------------


# Not reship and reship: with two lost orders neither runs automatically (see "other orders").
@pytest.mark.parametrize(
    ("first", "second"), [("refund", "refund"), ("refund", "reship"), ("reship", "refund")]
)
async def test_either_kind_makes_the_score_of_the_other_out_of_date(
    owner: Sessions, writer: Sessions, first: str, second: str
) -> None:
    # A reship needs the customer's other order to be finished.
    status = {"refund": "delivered", "reship": "shipped"}
    one = await _order(owner, charges=2, status=status[first])
    two = await _order(owner, charges=2, status=status[second], customer_id=one.customer_id)
    for case, kind in ((one, first), (two, second)):
        if kind == "refund":
            await _refund(writer, case, dry_run=True)
            await _score_refund(writer, case)
        else:
            await _call(writer, case, dry_run=True)
            await _score(writer, case)

    async def run(case: OrderCase, kind: str) -> Any:
        call = _refund if kind == "refund" else _call
        return await call(writer, case, dry_run=False)

    assert (await run(one, first)).ok
    result = await run(two, second)

    assert not result.ok and result.error == actions.REFUND_COUNT_CHANGED


async def test_reships_are_reported_and_counted_for_30_days(
    owner: Sessions, writer: Sessions
) -> None:
    case = await _order(owner)

    async def history(now: datetime = ANCHOR) -> tuple[int, int, int]:
        async with writer() as session:
            total = await repository.count_recent_refunds_and_reships(
                session, case.customer_id, now=now
            )
        async with owner() as session:
            params = GetCustomerInput(customer_id=case.customer_id)
            shown = (await repository.get_customer(session, params, now=now)).refund_history
        return shown.refunds_last_30_days, shown.reships_last_30_days, total

    assert await history() == (0, 0, 0)
    await _reship(writer, case)
    assert await history() == (0, 1, 1)
    assert await history(ANCHOR + timedelta(days=30)) == (0, 1, 1)
    assert await history(ANCHOR + timedelta(days=30, seconds=1)) == (0, 0, 0)
    await _undo(writer, case)
    assert await history() == (0, 0, 0)


async def test_an_approved_reship_is_rescored_with_earlier_reships(
    owner: Sessions, writer: Sessions
) -> None:
    held = await _order(owner, "delayed")
    await _held(owner, writer, held)
    other = await _order(owner, customer_id=held.customer_id)
    await _held(owner, writer, other)
    assert (await _execute_approved(writer, other)).ok

    assert (await _execute_approved(writer, held)).ok

    [action] = await _actions_for(owner, held.key)
    assert action.risk_breakdown is not None
    assert action.risk_breakdown["scored_refunds_and_reships_last_30_days"] == 1
    assert action.risk_score == 20  # reship 10, one earlier reship 10


# --- never automatic after a person said no --------------------------------------------------


@pytest.mark.parametrize("decision", [ActionStatus.UNDONE, ActionStatus.REJECTED])
@pytest.mark.parametrize("first", ["refund", "reship"])
@pytest.mark.parametrize("second", ["refund", "reship"])
async def test_after_an_undo_or_rejection_nothing_on_the_order_is_automatic(
    owner: Sessions, writer: Sessions, first: str, second: str, decision: ActionStatus
) -> None:
    case = await _order(owner, charges=2)
    if first == "refund":
        await _refund(writer, case, dry_run=True)
        await _score_refund(writer, case)
    else:
        await _call(writer, case, dry_run=True)
        await _score(writer, case)
    if decision == ActionStatus.UNDONE:
        call = _refund if first == "refund" else _call
        assert (await call(writer, case, dry_run=False)).ok
        assert (await _undo(writer, case)).ok
    else:
        async with owner() as session:
            await session.execute(
                update(Action).where(Action.idempotency_key == case.key).values(status="rejected")
            )
            await session.commit()

    again = await _again(owner, case)
    if second == "refund":
        refund = await _refund(writer, again, dry_run=True)
        assert refund.ok and refund.confirmed_duplicate is False  # a person can still approve
        with pytest.raises(ToolError, match=refunds.AUTO_NEEDS_DUPLICATE):
            await _score_refund(writer, again)
    else:
        reship = await _call(writer, again, dry_run=True)
        assert reship.ok and reship.confirmed_lost is False
        with pytest.raises(ToolError, match=reships.AUTO_NEEDS_LOST):
            await _score(writer, again)


async def test_a_no_on_one_order_does_not_affect_another(owner: Sessions, writer: Sessions) -> None:
    case = await _order(owner)
    await _reship(writer, case)
    await _undo(writer, case)
    await _finish(owner, case)

    other = await _order(owner, customer_id=case.customer_id)

    assert (await _reship(writer, other)).ok


# --- approval --------------------------------------------------------------------------------


async def test_an_approved_delayed_order_is_reshipped_once(
    owner: Sessions, writer: Sessions
) -> None:
    case = await _order(owner, "delayed", amount=CAP + 1)
    await _held(owner, writer, case)

    results = await asyncio.gather(*(_execute_approved(writer, case) for _ in range(3)))

    assert all(r.ok for r in results)
    assert len(await _shipments(owner, case)) == 2


async def test_an_approved_reship_is_refused_once_the_parcel_arrived(
    owner: Sessions, writer: Sessions
) -> None:
    case = await _order(owner, "delayed")
    await _held(owner, writer, case)
    await _set_shipment(owner, case, "delivered")

    first, again = await _execute_approved(writer, case), await _execute_approved(writer, case)

    assert not first.ok and first.error == reships.NOT_LOST_OR_DELAYED
    assert not again.ok and again.replayed and again.error == first.error
    assert await _status(owner, case) == ActionStatus.FAILED
    assert len(await _shipments(owner, case)) == 1


@pytest.mark.parametrize("path", ["automatic", "approved"])
async def test_a_retry_after_a_lost_answer_still_says_why_it_was_refused(
    owner: Sessions, writer: Sessions, path: str
) -> None:
    case = await _order(owner)
    await _call(writer, case, dry_run=True)
    await _score(writer, case, route="auto" if path == "automatic" else "approval")
    if path == "approved":
        await _approve(owner, case)
    async with owner() as session:
        await session.execute(
            update(Payment)
            .where(Payment.id == case.payment_id)
            .values(refunded_amount_paise=1, refunded_at=ANCHOR, status="partially_refunded")
        )
        await session.commit()

    async def execute() -> Any:
        if path == "approved":
            return await _execute_approved(writer, case)
        return await _call(writer, case, dry_run=False)

    first = await execute()
    again = await execute()

    for result in (first, again):
        assert not result.ok and result.error == reships.ORDER_REFUNDED
        assert result.handover_reason == "order_already_refunded"
    [action] = await _actions_for(owner, case.key)
    assert action.error == reships.ORDER_REFUNDED


async def test_a_reship_cannot_be_edited(owner: Sessions, writer: Sessions) -> None:
    case = await _order(owner)
    await _call(writer, case, dry_run=True)
    await _score(writer, case, route="approval")
    await _approve(owner, case, edited={"amount_paise": 1})

    with pytest.raises(ToolError, match=reships.NOT_EDITABLE):
        await _execute_approved(writer, case)
    assert len(await _shipments(owner, case)) == 1


# --- undo ------------------------------------------------------------------------------------


async def test_undo_cancels_the_reshipment_and_shows_the_original_again(
    owner: Sessions, writer: Sessions
) -> None:
    case = await _order(owner)
    await _reship(writer, case)

    async def shown() -> tuple[str, bool]:
        async with owner() as session:
            params = GetShipmentInput(customer_id=case.customer_id, order_id=case.order_id)
            shipment = await repository.get_shipment(session, params)
            orders = await repository.get_orders(
                session, GetOrdersInput(customer_id=case.customer_id)
            )
            [order] = [o for o in orders.orders if o.id == case.order_id]
            assert order.shipment_status == shipment.status, "both tools show the same shipment"
            return shipment.status.value, shipment.is_reshipment

    assert await shown() == ("label_created", True)
    first, second = await _undo(writer, case), await _undo(writer, case)

    assert first.ok and not first.replayed
    assert second.ok and second.replayed
    assert [s.status for s in await _shipments(owner, case)] == ["lost", "cancelled"]
    assert await shown() == ("lost", False)
    assert await _status(owner, case) == ActionStatus.UNDONE
    [action] = await _actions_for(owner, case.key)
    [audit] = await _actions_for(owner, f"undo:{action.id}")
    assert (audit.tool, audit.params["order_id"]) == ("undo_reship", str(case.order_id))
    assert audit.params["requested_by_unverified"] == "asha"


@pytest.mark.parametrize(
    "status", [s.value for s in ShipmentStatus if s != ShipmentStatus.LABEL_CREATED]
)
async def test_undo_is_refused_once_the_reshipment_moved(
    owner: Sessions, writer: Sessions, status: str
) -> None:
    case = await _order(owner)
    await _reship(writer, case)
    await _set_shipment(owner, case, status, reship=True)

    result = await _undo(writer, case)

    assert not result.ok and result.error == reships.ALREADY_ON_ITS_WAY
    assert (await _shipments(owner, case))[1].status == status
    assert await _status(owner, case) == ActionStatus.EXECUTED


async def test_after_an_undo_a_person_can_approve_a_second_reship(
    owner: Sessions, writer: Sessions
) -> None:
    case = await _order(owner)
    await _reship(writer, case)
    await _undo(writer, case)
    again = await _again(owner, case)
    await _held(owner, writer, again)

    result = await _execute_approved(writer, again)

    assert result.ok
    statuses = sorted(s.status for s in await _shipments(owner, case) if s.is_reshipment)
    assert statuses == ["cancelled", "label_created"]


# --- writer role -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM shipments",
        "UPDATE shipments SET carrier = 'x'",
        "UPDATE shipments SET order_id = gen_random_uuid()",
        "UPDATE shipments SET is_reshipment = false",
        "INSERT INTO shipments (order_id, carrier, status, last_event_at) "
        "VALUES (gen_random_uuid(), 'x', 'delivered', now())",
        "UPDATE orders SET status = 'paid'",
        "INSERT INTO orders (customer_id, items, amount_paise, status) "
        "VALUES (gen_random_uuid(), '[]', 1, 'paid')",
    ],
)
async def test_writer_role_gets_only_what_a_reship_needs(writer: Sessions, statement: str) -> None:
    async with writer() as session:
        assert await session.scalar(select(func.count(Shipment.id))) is not None
        with pytest.raises(DBAPIError, match="permission denied"):
            await session.execute(text(statement))
