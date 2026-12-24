"""The steps every write action goes through. All database writes of the MCP server start here.

What differs per tool (rules, the change itself, its reversal) is an ActionKind in KINDS; see
kinds.py, refunds.py and reships.py.

The agent graph calls these per action, never on the LLM's request:
1. run_action(dry_run=True) checks the rules and writes an audit row (status "proposed", or
   "failed" when a rule is broken). Nothing else is touched.
2. record_risk stores the graph's risk score and route on that row: "auto" keeps it
   "proposed", "approval" makes it "pending_approval", "blocked" makes it "blocked".
3. run_action(dry_run=False) with the same idempotency key runs only for a row scored
   "auto" below the approval threshold and not above the automatic cap. Under a per-customer
   lock it re-checks the rules with the target row locked, recounts the customer's recent refunds
   and reships (_refund_count_changed), makes the change and marks the audit row "executed"
   with an undo payload.

An action runs automatically only if its kind's auto_facts are met: our own data shows it is
owed, for the right order. The dry run reports it, record_risk refuses "auto" without it and
the execution checks it again. A person can approve any other.

Two more tools are called only by the admin API (backend/app/agents/approvals.py). They take
the action's key and read everything else from the database, never from the caller:
- execute_approved_action runs an action a person approved. The decision and any edit come from
  the approvals table. Under the same customer lock it re-checks the rules and re-scores with
  current facts; a score above BLOCK_ABOVE blocks it. Unlike automatic execution, a higher
  refund count alone does not refuse, and neither the cap nor the automatic rule applies.
- undo_action reverses the change with undo_payload, unless that is not possible any more,
  and adds its own audit row.

One audit row per idempotency key. A key seen before returns the stored outcome instead of
running again. Rule violations are results (ok=False) the agent can read; misuse of the protocol
(no dry run, reused key, not cleared by the risk gate) raises ToolError.
"""

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import Customer
from app.models.enums import ActionStatus, ApprovalDecision, CustomerPlan
from app.models.support import Action, Approval
from app.safety.risk import RiskInput, assess
from app.safety.risk_config import AUTO_BELOW
from ticketpilot_mcp.kinds import ActionInput, ActionKind, ActionResultOut, IdempotencyKey
from ticketpilot_mcp.refunds import REFUND
from ticketpilot_mcp.repository import count_recent_refunds_and_reships
from ticketpilot_mcp.reships import RESHIP
from ticketpilot_mcp.schemas import _Input

AnyKind = ActionKind[Any, Any, Any]
KINDS: dict[str, AnyKind] = {kind.tool: kind for kind in (REFUND, RESHIP)}

DRY_RUN_REQUIRED = "execution needs a successful dry run with this idempotency key"
KEY_REUSED = "this idempotency key was already used with different parameters"
NOT_CLEARED = "action is not cleared to run automatically (unscored, held or blocked)"
NO_PROPOSED_ACTION = "no proposed action with this idempotency key for this run and customer"
NOT_WAITING_FOR_SCORE = "action was already scored or not waiting for a score"
AUTO_NEEDS_LOW_SCORE = f"route 'auto' needs a risk score below {AUTO_BELOW}"
AUTO_ABOVE_CAP = "route 'auto' is not allowed above the auto-refund cap"
REFUND_COUNT_CHANGED = (
    "the customer got another refund or reship after this action was scored; it needs a person"
)
NOT_APPROVED = "no approved action with this idempotency key"
BLOCKED_AT_APPROVAL = "the risk score is now above the block threshold; nothing was done"
NOT_UNDOABLE = "no executed action with this idempotency key"
# Keys of actions.risk_breakdown set by the server, never taken from the caller.
_SCORED_COUNT_KEY = "scored_refunds_and_reships_last_30_days"

RiskRoute = Literal["auto", "approval", "blocked"]
_HELD_STATUS: dict[str, ActionStatus] = {
    "auto": ActionStatus.PROPOSED,
    "approval": ActionStatus.PENDING_APPROVAL,
    "blocked": ActionStatus.BLOCKED,
}

RequestedBy = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=200),
    Field(description="Who asked for the undo, for the audit log. Not a verified identity."),
]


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
    # The customer's refunds and reships the score was computed with; execution refuses if
    # the recount is higher.
    refunds_and_reships_last_30_days: int = Field(ge=0)


class RecordRiskOut(BaseModel):
    action_id: uuid.UUID
    status: ActionStatus
    risk_score: int
    route: RiskRoute


class UndoInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    idempotency_key: IdempotencyKey
    requested_by: RequestedBy


class UndoResultOut(BaseModel):
    ok: bool
    replayed: bool = Field(default=False, description="True when it was already undone.")
    action_id: uuid.UUID
    status: ActionStatus
    undone_at: datetime | None = None
    error: str | None = None


async def run_action[P: ActionInput, R: ActionResultOut, T](
    session: AsyncSession,
    kind: ActionKind[P, R, T],
    params: P,
    *,
    now: datetime,
    auto_cap_paise: int,
) -> R:
    """auto_cap_paise: the hard limit for actions that run without approval."""
    if params.dry_run:
        return await _dry_run(session, kind, params, now)
    return await _execute(session, kind, params, now, auto_cap_paise)


async def _dry_run[P: ActionInput, R: ActionResultOut, T](
    session: AsyncSession, kind: ActionKind[P, R, T], params: P, now: datetime
) -> R:
    existing = await _find(session, params.idempotency_key)
    if existing is not None:
        return await _replay(session, kind, existing, params)

    target = await kind.load(session, params, lock=False)
    error = await kind.violation(session, target, params)
    action_id = uuid.uuid4()
    status = ActionStatus.PROPOSED if error is None else ActionStatus.FAILED
    result = kind.result(params, action_id, status, target, error)
    if error is None:
        facts = await kind.auto_facts(session, target, params, now=now)
        result = kind.with_auto_facts(result, facts)
    stored_params = params.audit_params()
    if target is not None:
        stored_params["amount_paise"] = kind.amount_paise(target, params)
    inserted = await session.scalar(
        insert(Action)
        .values(
            id=action_id,
            run_id=params.run_id,
            tool=kind.tool,
            idempotency_key=params.idempotency_key,
            params=stored_params,
            dry_run_result=result.model_dump(
                mode="json", exclude={"action_id", "replayed", "dry_run"}
            ),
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
        return await _replay(session, kind, existing, params)
    return result


async def _execute[P: ActionInput, R: ActionResultOut, T](
    session: AsyncSession,
    kind: ActionKind[P, R, T],
    params: P,
    now: datetime,
    auto_cap_paise: int,
) -> R:
    await lock_customer(session, params.customer_id)
    # Locking the audit row serializes concurrent executions of the same key.
    action = await _find(session, params.idempotency_key, lock=True)
    if action is None:
        raise ToolError(DRY_RUN_REQUIRED)
    _require_same_action(action, kind, params)
    refused = action.status == ActionStatus.FAILED and action.error is not None
    if refused or action.status == ActionStatus.EXECUTED:
        return await _replay(session, kind, action, params)
    if action.status in (ActionStatus.PENDING_APPROVAL, ActionStatus.BLOCKED):
        raise ToolError(NOT_CLEARED)
    if action.status != ActionStatus.PROPOSED:
        raise ToolError(DRY_RUN_REQUIRED)
    if not _cleared_for_auto(action, auto_cap_paise):
        raise ToolError(NOT_CLEARED)

    # The rules first: a refund or reship of this very order also changes the count, and the
    # person who gets the ticket needs the real reason.
    target = await kind.load(session, params, lock=True)
    error = await kind.violation(session, target, params)
    if error is None:
        error = await _refund_count_changed(session, action, params.customer_id, now=now)
    if error is None and not (await kind.auto_facts(session, target, params, now=now)).met:
        error = kind.auto_no_longer_allowed
    if error is not None or target is None:
        return await _stop(session, kind, action, params, ActionStatus.FAILED, target, error)
    return await _apply(session, kind, action, target, params, now)


async def _apply[P: ActionInput, R: ActionResultOut, T](
    session: AsyncSession,
    kind: ActionKind[P, R, T],
    action: Action,
    target: T,
    params: P,
    now: datetime,
) -> R:
    """Make the change and its audit entry in one commit. Both rows must be locked."""
    result = await kind.apply(session, action, target, params, now)
    action.status = ActionStatus.EXECUTED.value
    action.executed_at = now
    await session.commit()
    return result


async def _stop[P: ActionInput, R: ActionResultOut, T](
    session: AsyncSession,
    kind: ActionKind[P, R, T],
    action: Action,
    params: P,
    status: ActionStatus,
    target: T | None,
    error: str | None,
) -> R:
    """End an action that may not run any more. Only its audit row changes; the reason is kept
    for a caller that never got this answer."""
    action.status = status.value
    action.error = error
    result = kind.result(params, action.id, status, target, error)
    await session.commit()
    return result


async def execute_approved_action(
    session: AsyncSession, idempotency_key: str, *, now: datetime, auto_cap_paise: int
) -> ActionResultOut:
    """Run an action a person approved, once. auto_cap_paise only labels the new score."""
    customer_id = await _customer_of(session, idempotency_key)
    if customer_id is None:
        raise ToolError(NOT_APPROVED)
    await lock_customer(session, customer_id)
    action = await _find(session, idempotency_key, lock=True)
    if action is None:
        raise ToolError(NOT_APPROVED)
    kind = KINDS[action.tool]
    params = await _approved_params(session, kind, action)
    if action.status == ActionStatus.EXECUTED:
        return await _executed_replay(session, kind, action, params)
    if action.status in (ActionStatus.FAILED, ActionStatus.BLOCKED):
        status = ActionStatus(action.status)
        failed = status == ActionStatus.FAILED
        error = action.error or (kind.failed_at_execution if failed else BLOCKED_AT_APPROVAL)
        result: ActionResultOut = kind.result(params, action.id, status, None, error)
        await session.commit()
        return result.model_copy(update={"replayed": True})
    if action.status != ActionStatus.APPROVED:
        raise ToolError(NOT_APPROVED)

    target = await kind.load(session, params, lock=True)
    violation = await kind.violation(session, target, params)
    if violation is not None or target is None:
        return await _stop(session, kind, action, params, ActionStatus.FAILED, target, violation)
    if await _rescore(session, kind, action, target, params, now, auto_cap_paise):
        blocked = ActionStatus.BLOCKED
        return await _stop(session, kind, action, params, blocked, target, BLOCKED_AT_APPROVAL)
    return await _apply(session, kind, action, target, params, now)


async def _customer_of(session: AsyncSession, key: str) -> uuid.UUID | None:
    """The customer on an action's audit row. Read without a lock: params never change."""
    params = await session.scalar(
        select(Action.params).where(Action.idempotency_key == key, Action.tool.in_(KINDS))
    )
    return None if params is None else uuid.UUID(params["customer_id"])


async def _approved_params(session: AsyncSession, kind: AnyKind, action: Action) -> Any:
    """The action as approved: the stored proposal, with the reviewer's change if edited."""
    decision = (
        await session.execute(
            select(Approval.decision, Approval.edited_params).where(Approval.action_id == action.id)
        )
    ).one_or_none()
    if decision is None or decision.decision == ApprovalDecision.REJECTED:
        raise ToolError(NOT_APPROVED)
    try:
        params = _stored_input(kind, action)
    except ValidationError:
        raise ToolError(NOT_APPROVED) from None
    if decision.decision == ApprovalDecision.EDITED:
        return kind.edited(params, decision.edited_params)
    return params


def _stored_input(kind: AnyKind, action: Action) -> Any:
    """The input an audit row was written for. Raises ValidationError on an unusable row."""
    asked = {k: v for k, v in action.params.items() if k in kind.input_model.model_fields}
    return kind.input_model.model_validate(
        asked
        | {
            "run_id": action.run_id,
            "idempotency_key": action.idempotency_key,
            "dry_run": False,
        }
    )


async def _rescore(
    session: AsyncSession,
    kind: AnyKind,
    action: Action,
    target: Any,
    params: ActionInput,
    now: datetime,
    auto_cap_paise: int,
) -> bool:
    """Score the approved action on current facts and store it. True when it is now blocked.

    The score the reviewer saw is kept under risk_breakdown["at_proposal"].
    """
    customer = (
        await session.execute(
            select(Customer.plan, Customer.lifetime_value_paise).where(
                Customer.id == params.customer_id
            )
        )
    ).one()
    recent = await count_recent_refunds_and_reships(session, params.customer_id, now=now)
    facts = await kind.auto_facts(session, target, params, now=now)
    assessment = assess(
        RiskInput(
            action=kind.tool,
            amount_paise=kind.amount_paise(target, params),
            refunds_and_reships_last_30_days=recent,
            plan=CustomerPlan(customer.plan),
            lifetime_value_paise=customer.lifetime_value_paise,
            previously_refunded_paise=kind.previously_refunded_paise(target),
            auto_rule_met=facts.owed,
            has_other_orders=facts.has_other_orders,
            wants_money_back=False,  # only decides who may approve, and a person has
        ),
        auto_cap_paise=auto_cap_paise,
    )
    action.risk_breakdown = assessment.model_dump(mode="json", exclude={"score"}) | {
        _SCORED_COUNT_KEY: recent,
        "at_proposal": {"risk_score": action.risk_score, **(action.risk_breakdown or {})},
    }
    action.risk_score = assessment.score
    return assessment.route == "blocked"


async def undo_action(session: AsyncSession, params: UndoInput, *, now: datetime) -> UndoResultOut:
    """Reverse an executed action, once, if its kind still allows it."""
    customer_id = await _customer_of(session, params.idempotency_key)
    if customer_id is None:
        raise ToolError(NOT_UNDOABLE)
    await lock_customer(session, customer_id)
    action = await _find(session, params.idempotency_key, lock=True)
    if action is not None and action.status == ActionStatus.UNDONE:
        result = UndoResultOut(
            ok=True,
            replayed=True,
            action_id=action.id,
            status=ActionStatus.UNDONE,
            undone_at=action.undone_at,
        )
        await session.commit()
        return result
    if action is None or action.status != ActionStatus.EXECUTED or action.undo_payload is None:
        raise ToolError(NOT_UNDOABLE)

    kind = KINDS[action.tool]
    error = await kind.undo(session, action, customer_id)
    if error is not None:
        result = UndoResultOut(
            ok=False, action_id=action.id, status=ActionStatus.EXECUTED, error=error
        )
        await session.commit()
        return result

    action.status = ActionStatus.UNDONE.value
    action.undone_at = now
    session.add(
        Action(
            run_id=action.run_id,
            tool=kind.undo_tool,
            idempotency_key=f"undo:{action.id}",
            params={
                "action_id": str(action.id),
                "customer_id": str(customer_id),
                **kind.undo_details(action.undo_payload),
                "requested_by_unverified": params.requested_by,
            },
            status=ActionStatus.EXECUTED.value,
            executed_at=now,
        )
    )
    result = UndoResultOut(ok=True, action_id=action.id, status=ActionStatus.UNDONE, undone_at=now)
    await session.commit()
    return result


async def _find(session: AsyncSession, key: str, *, lock: bool = False) -> Action | None:
    stmt = select(Action).where(Action.idempotency_key == key)
    if lock:
        stmt = stmt.with_for_update()
    action: Action | None = await session.scalar(stmt)
    return action


async def lock_customer(session: AsyncSession, customer_id: uuid.UUID) -> None:
    """Serialize actions and undos per customer. Every path that changes something calls this.

    Transaction-scoped advisory lock, held until the caller commits or rolls back, so one
    change and its audit row are committed before the next one counts the customer's refunds.
    LOCK ORDER, the same everywhere so that no two paths can deadlock: customer (this lock),
    then the action row, then the action's target row.
    """
    await session.execute(
        select(func.pg_advisory_xact_lock(func.hashtextextended(str(customer_id), 0)))
    )


async def _refund_count_changed(
    session: AsyncSession, action: Action, customer_id: uuid.UUID, *, now: datetime
) -> str | None:
    """For automatic execution, under lock_customer: is the score based on current facts?

    REFUND_COUNT_CHANGED when the customer now has more recent refunds and reships than it was
    scored with (or no scored count is stored), else None.
    """
    scored = (action.risk_breakdown or {}).get(_SCORED_COUNT_KEY)
    current = await count_recent_refunds_and_reships(session, customer_id, now=now)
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
    session: AsyncSession, params: RecordRiskInput, *, now: datetime, auto_cap_paise: int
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
    if params.route == "auto" and action.status == ActionStatus.PROPOSED:
        kind = KINDS[action.tool]
        proposed = _stored_input(kind, action)
        target = await kind.load(session, proposed, lock=False)
        if not (await kind.auto_facts(session, target, proposed, now=now)).met:
            raise ToolError(kind.auto_not_allowed)
    breakdown = params.risk_breakdown.model_dump(mode="json") | {
        "route": params.route,
        _SCORED_COUNT_KEY: params.refunds_and_reships_last_30_days,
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


def _require_same_action(action: Action, kind: AnyKind, params: ActionInput) -> None:
    # The row also has amount_paise, which a kind may work out itself, so only what the caller
    # gave is compared.
    asked = params.audit_params()
    if (
        action.tool != kind.tool
        or action.run_id != params.run_id
        or {key: action.params.get(key) for key in asked} != asked
    ):
        raise ToolError(KEY_REUSED)


async def _replay[P: ActionInput, R: ActionResultOut, T](
    session: AsyncSession, kind: ActionKind[P, R, T], action: Action, params: P
) -> R:
    """The stored outcome of an action seen before. Changes nothing."""
    _require_same_action(action, kind, params)
    status = ActionStatus(action.status)
    if status == ActionStatus.EXECUTED and action.undo_payload is not None:
        return await _executed_replay(session, kind, action, params)
    stored = dict(action.dry_run_result or {})
    if status == ActionStatus.FAILED and stored.get("ok"):
        error = action.error or kind.failed_at_execution
        stored |= {"ok": False, "error": error, "refundable_after_paise": None}
    stored |= {"status": status, "action_id": action.id, "replayed": True}
    result = kind.result_model.model_validate(stored | {"dry_run": params.dry_run})
    await session.commit()  # releases the row lock taken by _execute
    return result


async def _executed_replay[P: ActionInput, R: ActionResultOut, T](
    session: AsyncSession, kind: ActionKind[P, R, T], action: Action, params: P
) -> R:
    result = await kind.executed_result(session, action, params)
    await session.commit()  # releases the locks
    return result
