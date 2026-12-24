"""reship_order: when an order may be sent again, the new shipment and how to cancel it.

Only an order whose own shipment data says "lost" is reshipped automatically (and, as for every
action, only within the cap and below the approval threshold), and only when the customer has no
other open or recent order: a ticket does not say which order it is about, and the model can pick
the wrong one. "delayed" always needs a person;
any other status is refused, for people too. The order's amount counts as the reship's amount.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import Order, Shipment
from app.models.enums import ActionStatus, OrderStatus, ShipmentStatus
from app.models.support import Action
from app.safety.handover import ORDER_REFUNDED, ORDER_RESHIPPED
from ticketpilot_mcp.kinds import (
    ActionInput,
    ActionKind,
    ActionResultOut,
    AutoFacts,
    Reason,
)
from ticketpilot_mcp.order_rules import (
    has_active_reship,
    has_other_orders,
    has_refund,
    person_refused,
)
from ticketpilot_mcp.repository import ORDER_NOT_FOUND, current_shipment
from ticketpilot_mcp.schemas import OrderId

ORDER_NOT_SHIPPED = "only an order that is on its way can be reshipped"
NOT_LOST_OR_DELAYED = "the shipment is not lost or delayed, so the order cannot be reshipped"
FAILED_AT_EXECUTION = "the order changed after the dry run; it was not reshipped"
AUTO_NEEDS_LOST = (
    "route 'auto' is only allowed for a lost shipment of a customer without another open or recent "
    "order, and not after a person said no"
)
NO_LONGER_AUTO = (
    "the shipment is no longer lost or the customer now has another open or recent order; it was "
    "not reshipped and it needs a person"
)
NOT_EDITABLE = "a reship can only be approved as proposed or rejected"
ALREADY_ON_ITS_WAY = "the reshipment has already left, so it cannot be cancelled"

_RESHIPPABLE = (ShipmentStatus.LOST.value, ShipmentStatus.DELAYED.value)


class ReshipOrderInput(ActionInput):
    order_id: OrderId
    reason: Reason


class ReshipResultOut(ActionResultOut):
    order_id: uuid.UUID
    # The order's amount; None when the order is not visible.
    amount_paise: int | None = None
    # Set by the dry run only. It may run without a person if lost and there are no others.
    confirmed_lost: bool | None = None
    has_other_orders: bool | None = None
    # The new shipment, once executed.
    reshipment_id: uuid.UUID | None = None


@dataclass(frozen=True)
class OrderShipment:
    order: Order
    shipment: Shipment | None


class ReshipKind(ActionKind[ReshipOrderInput, ReshipResultOut, OrderShipment]):
    tool = "reship_order"
    undo_tool = "undo_reship"
    input_model = ReshipOrderInput
    result_model = ReshipResultOut
    auto_not_allowed = AUTO_NEEDS_LOST
    auto_no_longer_allowed = NO_LONGER_AUTO
    failed_at_execution = FAILED_AT_EXECUTION

    async def load(
        self, session: AsyncSession, params: ReshipOrderInput, *, lock: bool
    ) -> OrderShipment | None:
        """lock takes the shipment row: its status is what decides."""
        order = await session.scalar(
            select(Order).where(
                Order.id == params.order_id, Order.customer_id == params.customer_id
            )
        )
        if order is None:
            return None
        return OrderShipment(order, await current_shipment(session, order.id, lock=lock))

    async def violation(
        self, session: AsyncSession, target: OrderShipment | None, params: ReshipOrderInput
    ) -> str | None:
        if target is None:
            return ORDER_NOT_FOUND
        if await has_active_reship(session, target.order.id):
            return ORDER_RESHIPPED
        if await has_refund(session, target.order.id):
            return ORDER_REFUNDED
        if target.order.status != OrderStatus.SHIPPED:
            return ORDER_NOT_SHIPPED
        if target.shipment is None or target.shipment.status not in _RESHIPPABLE:
            return NOT_LOST_OR_DELAYED
        return None

    async def auto_facts(
        self,
        session: AsyncSession,
        target: OrderShipment | None,
        params: ReshipOrderInput,
        *,
        now: datetime,
    ) -> AutoFacts:
        if target is None or target.shipment is None:
            return AutoFacts(owed=False)
        lost = target.shipment.status == ShipmentStatus.LOST
        return AutoFacts(
            owed=lost and not await person_refused(session, target.order.id),
            has_other_orders=await has_other_orders(session, target.order, now=now),
        )

    def amount_paise(self, target: OrderShipment, params: ReshipOrderInput) -> int:
        return target.order.amount_paise

    def previously_refunded_paise(self, target: OrderShipment) -> int:
        return 0  # an order with a refund is never reshipped

    def edited(
        self, params: ReshipOrderInput, edited_params: dict[str, Any] | None
    ) -> ReshipOrderInput:
        raise ToolError(NOT_EDITABLE)

    def result(
        self,
        params: ReshipOrderInput,
        action_id: uuid.UUID,
        status: ActionStatus,
        target: OrderShipment | None,
        error: str | None,
    ) -> ReshipResultOut:
        return ReshipResultOut(
            ok=error is None,
            dry_run=params.dry_run,
            action_id=action_id,
            status=status,
            order_id=params.order_id,
            amount_paise=target.order.amount_paise if target is not None else None,
            error=error,
        )

    def with_auto_facts(self, result: ReshipResultOut, facts: AutoFacts) -> ReshipResultOut:
        return result.model_copy(
            update={"confirmed_lost": facts.owed, "has_other_orders": facts.has_other_orders}
        )

    async def executed_result(
        self, session: AsyncSession, action: Action, params: ReshipOrderInput
    ) -> ReshipResultOut:
        undo = action.undo_payload or {}
        return ReshipResultOut(
            ok=True,
            dry_run=params.dry_run,
            replayed=True,
            action_id=action.id,
            status=ActionStatus.EXECUTED,
            order_id=params.order_id,
            amount_paise=undo["amount_paise"],
            reshipment_id=undo["shipment_id"],
        )

    async def apply(
        self,
        session: AsyncSession,
        action: Action,
        target: OrderShipment,
        params: ReshipOrderInput,
        now: datetime,
    ) -> ReshipResultOut:
        if target.shipment is None:  # violation() has refused this before
            raise ToolError(NOT_LOST_OR_DELAYED)
        shipment_id = uuid.uuid4()
        # Not session.add: that also writes the unset columns, which this role may not.
        await session.execute(
            insert(Shipment).values(
                id=shipment_id,
                order_id=target.order.id,
                carrier=target.shipment.carrier,
                status=ShipmentStatus.LABEL_CREATED.value,
                is_reshipment=True,
                created_at=now,
            )
        )
        action.undo_payload = {
            "shipment_id": str(shipment_id),
            "order_id": str(target.order.id),
            "amount_paise": target.order.amount_paise,
        }
        result = self.result(params, action.id, ActionStatus.EXECUTED, target, None)
        return result.model_copy(update={"reshipment_id": shipment_id})

    async def undo(
        self, session: AsyncSession, action: Action, customer_id: uuid.UUID
    ) -> str | None:
        """Cancel the reshipment if it is still waiting to leave. The row lock keeps the
        carrier's next update out until the undo is committed."""
        undo = action.undo_payload or {}
        reshipment = await session.scalar(
            select(Shipment)
            .join(Order, Shipment.order_id == Order.id)
            .where(
                Shipment.id == uuid.UUID(undo["shipment_id"]),
                Order.customer_id == customer_id,
            )
            .with_for_update(of=Shipment)
        )
        if reshipment is None or reshipment.status != ShipmentStatus.LABEL_CREATED:
            return ALREADY_ON_ITS_WAY
        reshipment.status = ShipmentStatus.CANCELLED.value
        return None

    def undo_details(self, undo_payload: dict[str, Any]) -> dict[str, Any]:
        return dict(undo_payload)


RESHIP = ReshipKind()
