"""Rules about an order that hold for refunds and reships alike.

Call them under lock_customer (actions.py) when the answer decides an execution: every refund,
reship and undo takes that lock, so the answer cannot change before the commit.
"""

import uuid

from sqlalchemy import String, and_, cast, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import Payment, Shipment
from app.models.enums import ActionStatus, ShipmentStatus
from app.models.support import Action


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
