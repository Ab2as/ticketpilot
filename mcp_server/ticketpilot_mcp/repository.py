"""Read queries behind the MCP tools.

Every query is scoped to one customer. Payments and shipments have no customer_id column, so
they are reached only through orders.customer_id. An order that exists but belongs to someone
else gets the same error as an order that does not exist, so callers cannot probe for IDs.
"""

import uuid
from datetime import datetime, timedelta

from mcp.server.mcpserver.exceptions import ToolError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import Customer, Order, Payment, Shipment
from app.models.enums import CustomerPlan, OrderStatus, PaymentStatus, ShipmentStatus
from ticketpilot_mcp.schemas import (
    CustomerOut,
    GetCustomerInput,
    GetOrdersInput,
    GetPaymentsInput,
    GetShipmentInput,
    OrderItem,
    OrderOut,
    OrdersOut,
    PaymentOut,
    PaymentsOut,
    RefundHistory,
    ShipmentOut,
)

CUSTOMER_NOT_FOUND = "customer not found"
ORDER_NOT_FOUND = "order not found for this customer"
NO_SHIPMENT = "no shipment for this order yet"
REFUND_WINDOW = timedelta(days=30)

# Statuses where the money was taken; two of these on one order for the same amount look duplicated.
_CHARGED_STATUSES = (PaymentStatus.SUCCEEDED.value, PaymentStatus.PARTIALLY_REFUNDED.value)


async def require_customer(session: AsyncSession, customer_id: uuid.UUID) -> Customer:
    customer = await session.get(Customer, customer_id)
    if customer is None:
        raise ToolError(CUSTOMER_NOT_FOUND)
    return customer


async def _require_own_order(
    session: AsyncSession, customer_id: uuid.UUID, order_id: uuid.UUID
) -> None:
    owned = await session.scalar(
        select(Order.id).where(Order.id == order_id, Order.customer_id == customer_id)
    )
    if owned is None:
        raise ToolError(ORDER_NOT_FOUND)


async def count_recent_refunds(
    session: AsyncSession, customer_id: uuid.UUID, *, now: datetime
) -> int:
    """Payments of the customer refunded in the 30 days before `now`, or at any later time.

    The one definition of refunds_last_30_days: get_customer reports it, risk scoring uses
    that number, and execution recounts with it (count_recent_refunds_and_reships).
    `now` is the MCP server's clock (REFERENCE_NOW can pin it in local/test/demo). There is
    no upper bound, so a refund stamped later than a pinned clock still counts.
    """
    count = await session.scalar(
        select(func.count(Payment.id))
        .join(Order, Payment.order_id == Order.id)
        .where(
            Order.customer_id == customer_id,
            Payment.refunded_amount_paise > 0,
            Payment.refunded_at >= now - REFUND_WINDOW,
        )
    )
    return int(count or 0)


async def count_recent_reships(
    session: AsyncSession, customer_id: uuid.UUID, *, now: datetime
) -> int:
    """Orders of the customer reshipped in the same window. Undone reships do not count."""
    count = await session.scalar(
        select(func.count(Shipment.id))
        .join(Order, Shipment.order_id == Order.id)
        .where(
            Order.customer_id == customer_id,
            Shipment.is_reshipment,
            Shipment.status != ShipmentStatus.CANCELLED.value,
            Shipment.created_at >= now - REFUND_WINDOW,
        )
    )
    return int(count or 0)


async def count_recent_refunds_and_reships(
    session: AsyncSession, customer_id: uuid.UUID, *, now: datetime
) -> int:
    """What the risk score and the recount at execution count: both cost us money."""
    refunds = await count_recent_refunds(session, customer_id, now=now)
    return refunds + await count_recent_reships(session, customer_id, now=now)


# The order's live shipment: its reshipment if it has one, never a cancelled one.
_NOT_CANCELLED = Shipment.status != ShipmentStatus.CANCELLED.value
_LIVE_FIRST = (Shipment.is_reshipment.desc(), Shipment.created_at.desc(), Shipment.id)


async def current_shipment(
    session: AsyncSession, order_id: uuid.UUID, *, lock: bool = False
) -> Shipment | None:
    stmt = (
        select(Shipment)
        .where(Shipment.order_id == order_id, _NOT_CANCELLED)
        .order_by(*_LIVE_FIRST)
        .limit(1)
    )
    if lock:
        stmt = stmt.with_for_update()
    shipment: Shipment | None = await session.scalar(stmt)
    return shipment


async def _current_shipment_statuses(
    session: AsyncSession, order_ids: list[uuid.UUID]
) -> dict[uuid.UUID, ShipmentStatus]:
    """current_shipment's status for many orders in one query. Orders without one are absent."""
    rows = await session.execute(
        select(Shipment.order_id, Shipment.status)
        .distinct(Shipment.order_id)
        .where(Shipment.order_id.in_(order_ids), _NOT_CANCELLED)
        .order_by(Shipment.order_id, *_LIVE_FIRST)
    )
    return {order_id: ShipmentStatus(status) for order_id, status in rows}


async def _fully_refunded(session: AsyncSession, order_ids: list[uuid.UUID]) -> set[uuid.UUID]:
    """The orders whose charges were all returned in full. Failed and pending ones took no money."""
    rows = await session.scalars(
        select(Payment.order_id)
        .where(
            Payment.order_id.in_(order_ids),
            Payment.status.in_((*_CHARGED_STATUSES, PaymentStatus.REFUNDED.value)),
        )
        .group_by(Payment.order_id)
        .having(
            func.sum(Payment.amount_paise) > 0,
            func.sum(Payment.refunded_amount_paise) >= func.sum(Payment.amount_paise),
        )
    )
    return set(rows)


async def get_customer(
    session: AsyncSession, params: GetCustomerInput, *, now: datetime
) -> CustomerOut:
    customer = await require_customer(session, params.customer_id)
    count, total = (
        await session.execute(
            select(
                func.count(Payment.id),
                func.coalesce(func.sum(Payment.refunded_amount_paise), 0),
            )
            .join(Order, Payment.order_id == Order.id)
            .where(Order.customer_id == params.customer_id, Payment.refunded_amount_paise > 0)
        )
    ).one()
    recent = await count_recent_refunds(session, params.customer_id, now=now)
    reships = await count_recent_reships(session, params.customer_id, now=now)
    return CustomerOut(
        id=customer.id,
        name=customer.name,
        email=customer.email,
        plan=CustomerPlan(customer.plan),
        lifetime_value_paise=customer.lifetime_value_paise,
        created_at=customer.created_at,
        # SUM over BIGINT is NUMERIC in Postgres; the values are whole paise.
        refund_history=RefundHistory(
            refunded_payments_count=count,
            total_refunded_paise=int(total),
            refunds_last_30_days=recent,
            reships_last_30_days=reships,
        ),
    )


async def get_orders(session: AsyncSession, params: GetOrdersInput) -> OrdersOut:
    await require_customer(session, params.customer_id)
    orders = (
        await session.scalars(
            select(Order)
            .where(Order.customer_id == params.customer_id)
            .order_by(Order.created_at.desc(), Order.id)
            .limit(params.limit + 1)  # one more, to know whether older ones exist
        )
    ).all()
    has_more = len(orders) > params.limit
    orders = orders[: params.limit]
    shipments = await _current_shipment_statuses(session, [o.id for o in orders])
    refunded = await _fully_refunded(session, [o.id for o in orders])
    return OrdersOut(
        customer_id=params.customer_id,
        has_more=has_more,
        orders=[
            OrderOut(
                id=o.id,
                status=OrderStatus(o.status),
                amount_paise=o.amount_paise,
                items=[OrderItem.model_validate(item) for item in o.items],
                created_at=o.created_at,
                shipped_at=o.shipped_at,
                shipment_status=shipments.get(o.id),
                fully_refunded=o.id in refunded,
            )
            for o in orders
        ],
    )


async def get_payments(session: AsyncSession, params: GetPaymentsInput) -> PaymentsOut:
    await require_customer(session, params.customer_id)
    if params.order_id is not None:
        await _require_own_order(session, params.customer_id, params.order_id)

    # Counted before LIMIT, so a duplicate pair is flagged even if only one of them is returned.
    charges_for_same_amount = (
        func.count()
        .filter(Payment.status.in_(_CHARGED_STATUSES))
        .over(partition_by=(Payment.order_id, Payment.amount_paise))
        .label("charges_for_same_amount")
    )
    stmt = (
        select(Payment, charges_for_same_amount)
        .join(Order, Payment.order_id == Order.id)
        .where(Order.customer_id == params.customer_id)
        .order_by(Payment.created_at.desc(), Payment.id)
        .limit(params.limit + 1)  # one more, to know whether older ones exist
    )
    if params.order_id is not None:
        stmt = stmt.where(Payment.order_id == params.order_id)

    rows = (await session.execute(stmt)).all()
    return PaymentsOut(
        customer_id=params.customer_id,
        has_more=len(rows) > params.limit,
        payments=[
            PaymentOut(
                id=p.id,
                order_id=p.order_id,
                amount_paise=p.amount_paise,
                refunded_amount_paise=p.refunded_amount_paise,
                status=PaymentStatus(p.status),
                gateway_ref=p.gateway_ref,
                created_at=p.created_at,
                possible_duplicate=p.status in _CHARGED_STATUSES and same_amount > 1,
            )
            for p, same_amount in rows[: params.limit]
        ],
    )


async def get_shipment(session: AsyncSession, params: GetShipmentInput) -> ShipmentOut:
    await require_customer(session, params.customer_id)
    await _require_own_order(session, params.customer_id, params.order_id)
    shipment = await current_shipment(session, params.order_id)
    if shipment is None:
        raise ToolError(NO_SHIPMENT)
    return ShipmentOut(
        id=shipment.id,
        order_id=shipment.order_id,
        carrier=shipment.carrier,
        status=ShipmentStatus(shipment.status),
        last_event_at=shipment.last_event_at,
        created_at=shipment.created_at,
        is_reshipment=shipment.is_reshipment,
    )
