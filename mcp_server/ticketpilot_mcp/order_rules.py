"""Rules about an order that hold for refunds and reships alike.

Call them under lock_customer (app/core/locks.py) when the answer decides an execution: every
refund, reship and undo takes that lock, so the answer cannot change before the commit.
"""

import uuid
from datetime import datetime

from sqlalchemy import String, and_, cast, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import Order, Payment, Shipment
from app.models.enums import ActionStatus, OrderStatus, ShipmentStatus
from app.models.support import Action
from ticketpilot_mcp.repository import REFUND_WINDOW

_OPEN = (OrderStatus.PENDING.value, OrderStatus.PAID.value, OrderStatus.SHIPPED.value)


async def has_active_reship(session: AsyncSession, order_id: uuid.UUID) -> bool:
    """Whether the order was reshipped and the reship was not undone."""
    found = await session.scalar(
        select(Shipment.id)
        .where(
            Shipment.order_id == order_id,
            Shipment.is_reshipment,
            Shipment.status != ShipmentStatus.CANCELLED.value,
        )
        .limit(1)
    )
    return found is not None


async def has_refund(session: AsyncSession, order_id: uuid.UUID) -> bool:
    """Whether any money of the order was refunded, for whatever reason."""
    found = await session.scalar(
        select(Payment.id)
        .where(Payment.order_id == order_id, Payment.refunded_amount_paise > 0)
        .limit(1)
    )
    return found is not None


async def person_refused(session: AsyncSession, order_id: uuid.UUID) -> bool:
    """Whether a person undid or rejected a refund or a reship of this order.

    Then neither runs automatically on it again: asking again must not override a person.
    """
    payment_ids = select(cast(Payment.id, String)).where(Payment.order_id == order_id)
    found = await session.scalar(
        select(Action.id)
        .where(
            Action.status.in_((ActionStatus.UNDONE.value, ActionStatus.REJECTED.value)),
            or_(
                and_(
                    Action.tool == "issue_refund",
                    Action.params["payment_id"].astext.in_(payment_ids),
                ),
                and_(
                    Action.tool == "reship_order",
                    Action.params["order_id"].astext == str(order_id),
                ),
            ),
        )
        .limit(1)
    )
    return found is not None


async def has_other_orders(session: AsyncSession, order: Order, *, now: datetime) -> bool:
    """Whether the customer has another order that is still open or was placed recently.

    Recent is the same window and clock as the refund history: no upper bound, so an order dated
    after a pinned clock counts.
    """
    found = await session.scalar(
        select(Order.id)
        .where(
            Order.customer_id == order.customer_id,
            Order.id != order.id,
            or_(Order.status.in_(_OPEN), Order.created_at >= now - REFUND_WINDOW),
        )
        .limit(1)
    )
    return found is not None
