"""Write tools. Every database write the MCP server makes lives in this module.

issue_refund is called twice per action by the agent graph, never by the LLM:
1. dry_run=True checks the refund rules and writes an audit row (status "proposed", or
   "failed" when a rule is broken). Payments are not touched.
2. dry_run=False with the same idempotency key re-checks the rules with the payment row
   locked, makes the refund and marks the audit row "executed" with an undo payload.

One audit row per idempotency key. A key seen before returns the stored outcome instead of
acting again, so retries never refund twice. Reusing a key with different parameters is an
error. Rule violations are results (ok=False) the agent can read; misuse of the protocol
(no dry run, reused key) raises ToolError.
"""

import uuid
from datetime import datetime
from typing import Annotated, Any

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import Order, Payment
from app.models.enums import ActionStatus, PaymentStatus
from app.models.support import Action
from ticketpilot_mcp.schemas import _Input

TOOL = "issue_refund"

PAYMENT_NOT_FOUND = "payment not found for this customer"
NOT_REFUNDABLE = "payment was never charged, so it cannot be refunded"
ALREADY_REFUNDED = "payment is already fully refunded"
EXCEEDS_REFUNDABLE = "amount exceeds the payment's refundable amount"
FAILED_AT_EXECUTION = "the payment changed after the dry run; no refund was made"
DRY_RUN_REQUIRED = "execution needs a successful dry run with this idempotency key"
KEY_REUSED = "this idempotency key was already used with different parameters"

_CHARGED = (PaymentStatus.SUCCEEDED.value, PaymentStatus.PARTIALLY_REFUNDED.value)

IdempotencyKey = Annotated[
    str,
    StringConstraints(min_length=1, max_length=128),
    Field(description="Set by the agent graph, never by the LLM. Same key = same action."),
]
AmountPaise = Annotated[int, Field(gt=0, le=10**12, description="Amount to refund, in paise.")]
RefundReason = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
]


class IssueRefundInput(_Input):
    run_id: uuid.UUID
    idempotency_key: IdempotencyKey
    payment_id: uuid.UUID
    amount_paise: AmountPaise
    reason: RefundReason
    dry_run: bool

    def audit_params(self) -> dict[str, Any]:
        """What the action does, as stored in actions.params."""
        return self.model_dump(
            mode="json", include={"customer_id", "payment_id", "amount_paise", "reason"}
        )


class RefundResultOut(BaseModel):
    ok: bool
    dry_run: bool
    replayed: bool = Field(
        default=False, description="True when this key was seen before and nothing new was done."
    )
    action_id: uuid.UUID
    status: ActionStatus
    payment_id: uuid.UUID
    amount_paise: int
    refundable_before_paise: int | None = None
    refundable_after_paise: int | None = None
    error: str | None = None


async def issue_refund(
    session: AsyncSession, params: IssueRefundInput, *, now: datetime
) -> RefundResultOut:
    if params.dry_run:
        return await _dry_run(session, params)
    return await _execute(session, params, now)


async def _dry_run(session: AsyncSession, params: IssueRefundInput) -> RefundResultOut:
    existing = await _find(session, params.idempotency_key)
    if existing is not None:
        return await _replay(session, existing, params)

    payment = await _owned_payment(session, params, lock=False)
    error = _rule_violation(payment, params.amount_paise)
    action_id = uuid.uuid4()
    result = _result(
        params,
        action_id,
        ActionStatus.PROPOSED if error is None else ActionStatus.FAILED,
        payment,
        error,
    )
    stored = result.model_dump(mode="json", exclude={"action_id", "replayed", "dry_run"})
    inserted = await session.scalar(
        insert(Action)
        .values(
            id=action_id,
            run_id=params.run_id,
            tool=TOOL,
            idempotency_key=params.idempotency_key,
            params=params.audit_params(),
            dry_run_result=stored,
            status=result.status.value,
        )
        .on_conflict_do_nothing(index_elements=[Action.idempotency_key])
        .returning(Action.id)
    )
    await session.commit()
    if inserted is None:  # a concurrent call with the same key won the insert
        existing = await _find(session, params.idempotency_key)
        if existing is None:
            raise ToolError(DRY_RUN_REQUIRED)  # unreachable unless the row was deleted
        return await _replay(session, existing, params)
    return result


async def _execute(
    session: AsyncSession, params: IssueRefundInput, now: datetime
) -> RefundResultOut:
    # Locking the audit row serializes concurrent executions of the same key.
    action = await _find(session, params.idempotency_key, lock=True)
    if action is None:
        raise ToolError(DRY_RUN_REQUIRED)
    _require_same_action(action, params)
    if action.status == ActionStatus.EXECUTED:
        return await _replay(session, action, params)
    if action.status != ActionStatus.PROPOSED:
        raise ToolError(DRY_RUN_REQUIRED)

    payment = await _owned_payment(session, params, lock=True)
    error = _rule_violation(payment, params.amount_paise)
    if error is not None or payment is None:
        action.status = ActionStatus.FAILED.value
        result = _result(params, action.id, ActionStatus.FAILED, payment, error)
        await session.commit()
        return result

    result = _result(params, action.id, ActionStatus.EXECUTED, payment, None)
    action.undo_payload = {
        "payment_id": str(payment.id),
        "amount_paise": params.amount_paise,
        "previous_refunded_amount_paise": payment.refunded_amount_paise,
        "previous_refunded_at": (
            payment.refunded_at.isoformat() if payment.refunded_at is not None else None
        ),
        "previous_status": payment.status,
    }
    payment.refunded_amount_paise += params.amount_paise
    payment.refunded_at = now
    payment.status = (
        PaymentStatus.REFUNDED.value
        if payment.refunded_amount_paise == payment.amount_paise
        else PaymentStatus.PARTIALLY_REFUNDED.value
    )
    action.status = ActionStatus.EXECUTED.value
    action.executed_at = now
    await session.commit()
    return result


async def _find(session: AsyncSession, key: str, *, lock: bool = False) -> Action | None:
    stmt = select(Action).where(Action.idempotency_key == key)
    if lock:
        stmt = stmt.with_for_update()
    action: Action | None = await session.scalar(stmt)
    return action


async def _owned_payment(
    session: AsyncSession, params: IssueRefundInput, *, lock: bool
) -> Payment | None:
    """The payment, only if it belongs to the customer. Someone else's looks like a missing one."""
    stmt = (
        select(Payment)
        .join(Order, Payment.order_id == Order.id)
        .where(Payment.id == params.payment_id, Order.customer_id == params.customer_id)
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


def _result(
    params: IssueRefundInput,
    action_id: uuid.UUID,
    status: ActionStatus,
    payment: Payment | None,
    error: str | None,
) -> RefundResultOut:
    before = _refundable(payment) if payment is not None else None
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
        error=error,
    )


def _require_same_action(action: Action, params: IssueRefundInput) -> None:
    if (
        action.tool != TOOL
        or action.run_id != params.run_id
        or action.params != params.audit_params()
    ):
        raise ToolError(KEY_REUSED)


async def _replay(
    session: AsyncSession, action: Action, params: IssueRefundInput
) -> RefundResultOut:
    """The stored outcome of an action seen before. Changes nothing."""
    _require_same_action(action, params)
    status = ActionStatus(action.status)
    if status == ActionStatus.EXECUTED and action.undo_payload is not None:
        payment = await _owned_payment(session, params, lock=False)
        before = (
            payment.amount_paise - action.undo_payload["previous_refunded_amount_paise"]
            if payment is not None
            else None
        )
        result = RefundResultOut(
            ok=True,
            dry_run=params.dry_run,
            replayed=True,
            action_id=action.id,
            status=status,
            payment_id=params.payment_id,
            amount_paise=params.amount_paise,
            refundable_before_paise=before,
            refundable_after_paise=before - params.amount_paise if before is not None else None,
        )
    else:
        stored = dict(action.dry_run_result or {})
        if status == ActionStatus.FAILED and stored.get("ok"):
            stored |= {"ok": False, "error": FAILED_AT_EXECUTION, "refundable_after_paise": None}
        stored |= {"status": status, "action_id": action.id, "replayed": True}
        result = RefundResultOut.model_validate(stored | {"dry_run": params.dry_run})
    await session.commit()  # releases the row lock taken by _execute
    return result
