"""Write tools. Every database write the MCP server makes lives in this module.

The agent graph calls these per action, never on the LLM's request:
1. issue_refund(dry_run=True) checks the refund rules and writes an audit row (status
   "proposed", or "failed" when a rule is broken). Payments are not touched.
2. record_risk stores the graph's risk score and route on that row: "auto" keeps it
   "proposed", "approval" makes it "pending_approval", "blocked" makes it "blocked".
3. issue_refund(dry_run=False) with the same idempotency key runs only for a row scored
   "auto" below the approval threshold and not above the auto-refund cap. Under a per-customer
   lock it recounts the customer's recent refunds (_refund_count_changed), re-checks the
   rules with the payment row locked, makes the refund and marks the audit row "executed"
   with an undo payload.

One audit row per idempotency key. A key seen before returns the stored outcome instead of
acting again, so retries never refund twice. Reusing a key with different parameters is an
error. Rule violations are results (ok=False) the agent can read; misuse of the protocol
(no dry run, reused key, not cleared by the risk gate) raises ToolError.
"""

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import Order, Payment
from app.models.enums import ActionStatus, PaymentStatus
from app.models.support import Action
from app.safety.risk_config import AUTO_BELOW
from ticketpilot_mcp.repository import count_recent_refunds
from ticketpilot_mcp.schemas import _Input

TOOL = "issue_refund"

PAYMENT_NOT_FOUND = "payment not found for this customer"
NOT_REFUNDABLE = "payment was never charged, so it cannot be refunded"
ALREADY_REFUNDED = "payment is already fully refunded"
EXCEEDS_REFUNDABLE = "amount exceeds the payment's refundable amount"
FAILED_AT_EXECUTION = "the payment changed after the dry run; no refund was made"
DRY_RUN_REQUIRED = "execution needs a successful dry run with this idempotency key"
KEY_REUSED = "this idempotency key was already used with different parameters"
NOT_CLEARED = "action is not cleared to run automatically (unscored, held or blocked)"
NO_PROPOSED_ACTION = "no proposed action with this idempotency key for this run and customer"
NOT_WAITING_FOR_SCORE = "action was already scored or not waiting for a score"
AUTO_NEEDS_LOW_SCORE = f"route 'auto' needs a risk score below {AUTO_BELOW}"
AUTO_ABOVE_CAP = "route 'auto' is not allowed above the auto-refund cap"
REFUND_COUNT_CHANGED = (
    "the customer was refunded again after this action was scored; it needs a person"
)
# Keys of actions.risk_breakdown set by the server, never taken from the caller.
_SCORED_COUNT_KEY = "scored_refunds_last_30_days"

RiskRoute = Literal["auto", "approval", "blocked"]
_HELD_STATUS: dict[str, ActionStatus] = {
    "auto": ActionStatus.PROPOSED,
    "approval": ActionStatus.PENDING_APPROVAL,
    "blocked": ActionStatus.BLOCKED,
}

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
    # Already refunded on this payment before this action; None when the payment is not visible.
    previously_refunded_paise: int | None = None
    error: str | None = None


class RiskFactorIn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    factor: str = Field(min_length=1, max_length=64)
    points: int = Field(ge=-100, le=100)
    detail: str = Field(default="", max_length=200)


class RiskBreakdownIn(BaseModel):
    """What the graph may store as a score's breakdown. Size-limited; unknown keys refused."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    factors: list[RiskFactorIn] = Field(max_length=10)
    route_reasons: list[Annotated[str, StringConstraints(max_length=64)]] = Field(
        default=[], max_length=5
    )


class RecordRiskInput(_Input):
    run_id: uuid.UUID
    idempotency_key: IdempotencyKey
    risk_score: int = Field(ge=0, le=100)
    risk_breakdown: RiskBreakdownIn
    route: RiskRoute
    # The customer's refunds_last_30_days the score was computed with; execution refuses if
    # the recount is higher.
    refunds_last_30_days: int = Field(ge=0)


class RecordRiskOut(BaseModel):
    action_id: uuid.UUID
    status: ActionStatus
    risk_score: int
    route: RiskRoute


async def issue_refund(
    session: AsyncSession, params: IssueRefundInput, *, now: datetime, auto_cap_paise: int
) -> RefundResultOut:
    """auto_cap_paise: the hard limit for refunds that run without approval."""
    if params.dry_run:
        return await _dry_run(session, params)
    return await _execute(session, params, now, auto_cap_paise)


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
    session: AsyncSession, params: IssueRefundInput, now: datetime, auto_cap_paise: int
) -> RefundResultOut:
    await lock_customer(session, params.customer_id)
    # Locking the audit row serializes concurrent executions of the same key.
    action = await _find(session, params.idempotency_key, lock=True)
    if action is None:
        raise ToolError(DRY_RUN_REQUIRED)
    _require_same_action(action, params)
    if action.status == ActionStatus.EXECUTED:
        return await _replay(session, action, params)
    if action.status in (ActionStatus.PENDING_APPROVAL, ActionStatus.BLOCKED):
        raise ToolError(NOT_CLEARED)
    if action.status != ActionStatus.PROPOSED:
        raise ToolError(DRY_RUN_REQUIRED)
    if not _cleared_for_auto(action, auto_cap_paise):
        raise ToolError(NOT_CLEARED)

    stale = await _refund_count_changed(session, action, params.customer_id, now=now)
    if stale is not None:
        action.status = ActionStatus.FAILED.value
        result = _result(params, action.id, ActionStatus.FAILED, None, stale)
        await session.commit()
        return result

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
        previously_refunded_paise=payment.refunded_amount_paise if payment is not None else None,
        error=error,
    )


async def lock_customer(session: AsyncSession, customer_id: uuid.UUID) -> None:
    """Serialize refunds and undos per customer. Every path that changes a payment calls this.

    Transaction-scoped advisory lock, held until the caller commits or rolls back, so one
    change and its audit row are committed before the next one counts the customer's refunds.
    LOCK ORDER, the same everywhere so that no two paths can deadlock: customer (this lock),
    then the action row, then the payment row.
    """
    await session.execute(
        select(func.pg_advisory_xact_lock(func.hashtextextended(str(customer_id), 0)))
    )


async def _refund_count_changed(
    session: AsyncSession, action: Action, customer_id: uuid.UUID, *, now: datetime
) -> str | None:
    """For automatic execution, under lock_customer: is the score based on current facts?

    REFUND_COUNT_CHANGED when the customer now has more recent refunds than the action was
    scored with (or no scored count is stored), else None.
    """
    scored = (action.risk_breakdown or {}).get(_SCORED_COUNT_KEY)
    current = await count_recent_refunds(session, customer_id, now=now)
    if not isinstance(scored, int) or current > scored:
        return REFUND_COUNT_CHANGED
    return None


def _cleared_for_auto(action: Action, auto_cap_paise: int) -> bool:
    """Scored by record_risk with route auto, below the approval threshold and the cap."""
    route = (action.risk_breakdown or {}).get("route")
    return (
        action.risk_score is not None
        and action.risk_score < AUTO_BELOW
        and route == "auto"
        and action.params["amount_paise"] <= auto_cap_paise
    )


async def record_risk(
    session: AsyncSession, params: RecordRiskInput, *, auto_cap_paise: int
) -> RecordRiskOut:
    """Store the risk score and route on a proposed action. A retry with the same values is
    a replay; any other change to a scored action is refused."""
    if params.route == "auto" and params.risk_score >= AUTO_BELOW:
        raise ToolError(AUTO_NEEDS_LOW_SCORE)
    action = await _find(session, params.idempotency_key, lock=True)
    if (
        action is None
        or action.run_id != params.run_id
        or action.params.get("customer_id") != str(params.customer_id)
    ):
        raise ToolError(NO_PROPOSED_ACTION)
    if params.route == "auto" and action.params["amount_paise"] > auto_cap_paise:
        raise ToolError(AUTO_ABOVE_CAP)
    breakdown = params.risk_breakdown.model_dump(mode="json") | {
        "route": params.route,
        _SCORED_COUNT_KEY: params.refunds_last_30_days,
    }
    result = RecordRiskOut(
        action_id=action.id,
        status=_HELD_STATUS[params.route],
        risk_score=params.risk_score,
        route=params.route,
    )
    if action.risk_score is not None:
        if (action.risk_score, action.risk_breakdown, action.status) != (
            params.risk_score,
            breakdown,
            result.status,
        ):
            raise ToolError(NOT_WAITING_FOR_SCORE)
        await session.commit()  # same values: a retry, nothing to change
        return result
    if action.status != ActionStatus.PROPOSED:
        raise ToolError(NOT_WAITING_FOR_SCORE)
    action.risk_score = params.risk_score
    action.risk_breakdown = breakdown
    action.status = result.status.value
    await session.commit()
    return result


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
