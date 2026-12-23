"""issue_refund: the refund rules, the change to the payment and how to reverse it.

Only a confirmed duplicate charge (is_confirmed_duplicate) runs automatically: whether a refund
is owed is decided from our payments, not by a model. A person can approve any other.
"""

import uuid
from datetime import datetime
from typing import Annotated, Any

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field
from sqlalchemy import String, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import Order, Payment
from app.models.enums import ActionStatus, PaymentStatus
from app.models.support import Action
from ticketpilot_mcp.kinds import ActionInput, ActionKind, ActionResultOut, Reason

TOOL = "issue_refund"

PAYMENT_NOT_FOUND = "payment not found for this customer"
NOT_REFUNDABLE = "payment was never charged, so it cannot be refunded"
ALREADY_REFUNDED = "payment is already fully refunded"
EXCEEDS_REFUNDABLE = "amount exceeds the payment's refundable amount"
FAILED_AT_EXECUTION = "the payment changed after the dry run; no refund was made"
AUTO_NEEDS_DUPLICATE = "route 'auto' is only allowed for a confirmed duplicate charge"
NOT_DUPLICATE_ANYMORE = (
    "the payment is no longer a duplicate charge; no refund was made and it needs a person"
)
INVALID_EDIT = "the edited amount must be a positive number of paise below the proposed amount"
PAYMENT_CHANGED = "the payment changed after the refund; undo it by hand"

_CHARGED = (PaymentStatus.SUCCEEDED.value, PaymentStatus.PARTIALLY_REFUNDED.value)

AmountPaise = Annotated[int, Field(gt=0, le=10**12, description="Amount to refund, in paise.")]


class IssueRefundInput(ActionInput):
    payment_id: uuid.UUID
    amount_paise: AmountPaise
    reason: Reason


class RefundResultOut(ActionResultOut):
    payment_id: uuid.UUID
    amount_paise: int
    refundable_before_paise: int | None = None
    refundable_after_paise: int | None = None
    # Already refunded on this payment before this action; None when the payment is not visible.
    previously_refunded_paise: int | None = None
    # Set by the dry run only: whether this may run without a person (is_confirmed_duplicate).
    confirmed_duplicate: bool | None = None


class RefundKind(ActionKind[IssueRefundInput, RefundResultOut, Payment]):
    tool = "issue_refund"
    undo_tool = "undo_refund"
    input_model = IssueRefundInput
    result_model = RefundResultOut
    auto_not_allowed = AUTO_NEEDS_DUPLICATE
    auto_no_longer_allowed = NOT_DUPLICATE_ANYMORE
    failed_at_execution = FAILED_AT_EXECUTION

    async def load(
        self, session: AsyncSession, params: IssueRefundInput, *, lock: bool
    ) -> Payment | None:
        return await _owned_payment(session, params.customer_id, params.payment_id, lock=lock)

    async def violation(
        self, session: AsyncSession, target: Payment | None, params: IssueRefundInput
    ) -> str | None:
        return _rule_violation(target, params.amount_paise)

    async def auto_rule_met(
        self, session: AsyncSession, target: Payment | None, params: IssueRefundInput
    ) -> bool:
        return await is_confirmed_duplicate(session, target, params.amount_paise)

    def amount_paise(self, target: Payment, params: IssueRefundInput) -> int:
        return params.amount_paise

    def previously_refunded_paise(self, target: Payment) -> int:
        return target.refunded_amount_paise

    def edited(
        self, params: IssueRefundInput, edited_params: dict[str, Any] | None
    ) -> IssueRefundInput:
        """The refund with the reviewer's lower amount."""
        amount = (edited_params or {}).get("amount_paise")
        if type(amount) is not int or not 0 < amount < params.amount_paise:
            raise ToolError(INVALID_EDIT)
        return params.model_copy(update={"amount_paise": amount})

    def result(
        self,
        params: IssueRefundInput,
        action_id: uuid.UUID,
        status: ActionStatus,
        target: Payment | None,
        error: str | None,
    ) -> RefundResultOut:
        before = _refundable(target) if target is not None else None
        return RefundResultOut(
            ok=error is None,
            dry_run=params.dry_run,
            action_id=action_id,
            status=status,
            payment_id=params.payment_id,
            amount_paise=params.amount_paise,
            refundable_before_paise=before,
            refundable_after_paise=before - params.amount_paise
            if before is not None and error is None
            else None,
            previously_refunded_paise=target.refunded_amount_paise if target is not None else None,
            error=error,
        )

    def with_auto_rule(self, result: RefundResultOut, met: bool) -> RefundResultOut:
        return result.model_copy(update={"confirmed_duplicate": met})

    async def executed_result(
        self, session: AsyncSession, action: Action, params: IssueRefundInput
    ) -> RefundResultOut:
        """From the undo payload: a reviewer may have lowered the amount."""
        undo = action.undo_payload or {}
        payment = await self.load(session, params, lock=False)
        before = (
            payment.amount_paise - undo["previous_refunded_amount_paise"]
            if payment is not None
            else None
        )
        return RefundResultOut(
            ok=True,
            dry_run=params.dry_run,
            replayed=True,
            action_id=action.id,
            status=ActionStatus.EXECUTED,
            payment_id=params.payment_id,
            amount_paise=undo["amount_paise"],
            refundable_before_paise=before,
            refundable_after_paise=before - undo["amount_paise"] if before is not None else None,
        )

    async def apply(
        self,
        session: AsyncSession,
        action: Action,
        target: Payment,
        params: IssueRefundInput,
        now: datetime,
    ) -> RefundResultOut:
        result = self.result(params, action.id, ActionStatus.EXECUTED, target, None)
        action.undo_payload = {
            "payment_id": str(target.id),
            "amount_paise": params.amount_paise,
            "previous_refunded_amount_paise": target.refunded_amount_paise,
            "previous_refunded_at": (
                target.refunded_at.isoformat() if target.refunded_at is not None else None
            ),
            "previous_status": target.status,
        }
        target.refunded_amount_paise += params.amount_paise
        target.refunded_at = now
        target.status = _status_after_refund(target, target.refunded_amount_paise)
        return result

    async def undo(
        self, session: AsyncSession, action: Action, customer_id: uuid.UUID
    ) -> str | None:
        """Put the refund columns back, unless something touched the payment since."""
        undo = action.undo_payload or {}
        payment_id = uuid.UUID(undo["payment_id"])
        payment = await _owned_payment(session, customer_id, payment_id, lock=True)
        if payment is None or not _unchanged_since(action, payment):
            return PAYMENT_CHANGED
        previous_at = undo["previous_refunded_at"]
        payment.refunded_amount_paise = undo["previous_refunded_amount_paise"]
        payment.refunded_at = datetime.fromisoformat(previous_at) if previous_at else None
        payment.status = undo["previous_status"]
        return None

    def undo_details(self, undo_payload: dict[str, Any]) -> dict[str, Any]:
        return {key: undo_payload[key] for key in ("payment_id", "amount_paise")}


REFUND = RefundKind()


def _unchanged_since(action: Action, payment: Payment) -> bool:
    """Whether the payment's refund columns are exactly what this action left behind."""
    undo = action.undo_payload or {}
    refunded = undo["previous_refunded_amount_paise"] + undo["amount_paise"]
    return (payment.refunded_amount_paise, payment.refunded_at, payment.status) == (
        refunded,
        action.executed_at,
        _status_after_refund(payment, refunded),
    )


def _status_after_refund(payment: Payment, refunded_paise: int) -> str:
    if refunded_paise == payment.amount_paise:
        return PaymentStatus.REFUNDED.value
    return PaymentStatus.PARTIALLY_REFUNDED.value


async def _owned_payment(
    session: AsyncSession, customer_id: uuid.UUID, payment_id: uuid.UUID, *, lock: bool
) -> Payment | None:
    """The payment, only if it belongs to the customer. Someone else's looks like a missing one."""
    stmt = (
        select(Payment)
        .join(Order, Payment.order_id == Order.id)
        .where(Payment.id == payment_id, Order.customer_id == customer_id)
    )
    if lock:
        stmt = stmt.with_for_update(of=Payment)
    payment: Payment | None = await session.scalar(stmt)
    return payment


def _refundable(payment: Payment) -> int:
    return payment.amount_paise - payment.refunded_amount_paise


def _rule_violation(payment: Payment | None, amount_paise: int) -> str | None:
    if payment is None:
        return PAYMENT_NOT_FOUND
    if payment.status == PaymentStatus.REFUNDED or (
        payment.status in _CHARGED and _refundable(payment) <= 0
    ):
        return ALREADY_REFUNDED
    if payment.status not in _CHARGED:
        return NOT_REFUNDABLE
    if amount_paise > _refundable(payment):
        return EXCEEDS_REFUNDABLE
    return None


async def is_confirmed_duplicate(
    session: AsyncSession, payment: Payment | None, amount_paise: int
) -> bool:
    """Whether refunding amount_paise gives back exactly one charge that was made twice.

    The whole, untouched charge is refunded, the same order has another untouched charge of the
    same amount, and the order is still paid in full afterwards (two equal part payments are not
    a duplicate). After one of a pair is refunded, the other is no longer a duplicate.

    False too once a person undid or rejected a refund on the order: asking again must not
    override them.
    """
    if (
        payment is None
        or payment.status != PaymentStatus.SUCCEEDED
        or payment.refunded_amount_paise != 0
        or payment.amount_paise != amount_paise
    ):
        return False
    other = await session.scalar(
        select(Payment.id)
        .where(
            Payment.order_id == payment.order_id,
            Payment.id != payment.id,
            Payment.amount_paise == payment.amount_paise,
            Payment.status == PaymentStatus.SUCCEEDED.value,
            Payment.refunded_amount_paise == 0,
        )
        .limit(1)
    )
    if other is None or await _person_refused_refund(session, payment.order_id):
        return False
    order_amount = await session.scalar(
        select(Order.amount_paise).where(Order.id == payment.order_id)
    )
    paid = await session.scalar(
        select(func.sum(Payment.amount_paise - Payment.refunded_amount_paise)).where(
            Payment.order_id == payment.order_id, Payment.status.in_(_CHARGED)
        )
    )
    return order_amount is not None and int(paid or 0) - amount_paise >= order_amount


async def _person_refused_refund(session: AsyncSession, order_id: uuid.UUID) -> bool:
    """Whether a person undid or rejected a refund of any payment on this order."""
    payment_ids = select(cast(Payment.id, String)).where(Payment.order_id == order_id)
    refused = await session.scalar(
        select(Action.id)
        .where(
            Action.tool == TOOL,
            Action.status.in_((ActionStatus.UNDONE.value, ActionStatus.REJECTED.value)),
            Action.params["payment_id"].astext.in_(payment_ids),
        )
        .limit(1)
    )
    return refused is not None
