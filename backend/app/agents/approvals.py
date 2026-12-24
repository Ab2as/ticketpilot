"""A person's decision on a held refund or reship: approve (a refund perhaps with a lower
amount), reject, undo.

This module records decisions and keeps the ticket in step. It never changes a payment
or a shipment: the MCP server does that (execute_approved_action, undo_action) and reads the
decision itself.

Approving stores the decision first and executes second, so a crash or an unreachable MCP
server in between leaves the action "approved" and the same approval can be sent again. The
MCP server executes one idempotency key at most once, so a repeat never acts twice. After
each call the action row, not the tool's answer, says what happened: an answer can be lost
after the change was committed.

Lock order here: action, then run and ticket. No transaction is open during an MCP call.
"""

import asyncio
import json
import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel
from sqlalchemy import and_, func, or_, select, true
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.mcp_client import McpConfigError, ToolResult
from app.agents.replies import NEEDS_HUMAN_REPLY, refund_reply, reship_reply
from app.agents.runner import ToolsFactory
from app.core.config import Settings
from app.demo.access import Scope, in_scope
from app.models.business import Customer, Payment
from app.models.enums import ActionStatus, ApprovalDecision, TicketStatus
from app.models.support import Action, AgentRun, Approval, Ticket
from app.safety.handover import HANDOVER_REASONS, handover_reason_for
from app.safety.risk_config import BLOCK_ABOVE

logger = logging.getLogger("ticketpilot.approvals")

REFUND_TOOL = "issue_refund"
RESHIP_TOOL = "reship_order"
ACTION_TOOLS = (REFUND_TOOL, RESHIP_TOOL)

# A run without an outcome is still going, or its process died before saving it. After this
# long it is dead (well beyond the default step limit times LLM timeout and retries), so a person
# may decide.
STALE_RUN_AFTER = timedelta(hours=1)

# How a decided action ends the run: graph_state outcome and reason.
_ENDINGS: dict[ActionStatus, tuple[str, str]] = {
    ActionStatus.EXECUTED: ("action_executed", "approved_and_executed"),
    ActionStatus.FAILED: ("needs_human", "approved_but_failed"),
    ActionStatus.BLOCKED: ("needs_human", "approved_but_blocked"),
    ActionStatus.REJECTED: ("needs_human", "rejected_by_reviewer"),
    ActionStatus.UNDONE: ("needs_human", "refund_undone"),
}
RESHIP_UNDONE = "reship_undone"


class ActionNotFoundError(Exception):
    """No refund or reship with this id."""


class DecisionConflictError(Exception):
    """The action's current state does not allow this. The message is safe to return."""


class InvalidEditError(Exception):
    """This edit is not allowed. The message is safe to return."""


class ExecutionUnavailableError(Exception):
    """The MCP server could not be reached; sending the same request again is safe."""


class ExecutionFailedError(Exception):
    """The tool raised an error or is misconfigured: someone must look at the logs."""


class PendingAction(BaseModel):
    action_id: uuid.UUID
    ticket_id: uuid.UUID
    run_id: uuid.UUID
    tool: str
    # Other than pending_approval: a step was cut off. See list_pending for how to finish it.
    status: ActionStatus
    params: dict[str, Any]
    edited_params: dict[str, Any] | None
    dry_run_result: dict[str, Any] | None
    risk_score: int | None
    risk_breakdown: dict[str, Any] | None
    created_at: datetime


class ActionOutcome(BaseModel):
    action_id: uuid.UUID
    ticket_id: uuid.UUID
    status: ActionStatus
    amount_paise: int
    risk_score: int | None
    executed_at: datetime | None
    undone_at: datetime | None
    # Why it was refused at execution.
    error: str | None
    customer_reply: str


class ApprovalService:
    def __init__(
        self,
        *,
        sessionmaker: async_sessionmaker[AsyncSession],
        tools_factory: ToolsFactory,
        settings: Settings,
    ) -> None:
        self._sessionmaker = sessionmaker
        self._tools_factory = tools_factory
        self._settings = settings

    async def pending(self, limit: int, *, scope: Scope) -> list[PendingAction]:
        """Actions that need a person, oldest first: to decide, or to finish a cut-off step.

        Cut off means approved but not executed, or changed by the MCP server while the run
        and ticket do not show it yet (see _apply_ending).
        """
        reason = func.coalesce(AgentRun.graph_state["reason"].astext, "")
        unsettled = [
            and_(
                Action.status == status,
                reason.not_in(_settled_reasons(status)),
                # Without an approval the action was automatic; the runner settles those.
                Approval.id.is_not(None) if status != ActionStatus.UNDONE else true(),
            )
            for status in (
                ActionStatus.EXECUTED,
                ActionStatus.FAILED,
                ActionStatus.BLOCKED,
                ActionStatus.UNDONE,
            )
        ]
        stmt = (
            select(Action, AgentRun.ticket_id, Approval.edited_params)
            .join(AgentRun, Action.run_id == AgentRun.id)
            .join(Ticket, AgentRun.ticket_id == Ticket.id)
            .join(Customer, Ticket.customer_id == Customer.id)
            .outerjoin(Approval, Approval.action_id == Action.id)
            .where(
                in_scope(scope),
                Action.tool.in_(ACTION_TOOLS),
                or_(
                    Action.status.in_([ActionStatus.PENDING_APPROVAL, ActionStatus.APPROVED]),
                    *unsettled,
                ),
                or_(
                    AgentRun.graph_state["outcome"].astext.is_not(None),
                    AgentRun.created_at < datetime.now(UTC) - STALE_RUN_AFTER,
                ),
            )
            .order_by(Action.created_at, Action.id)
            .limit(limit)
        )
        async with self._sessionmaker() as session:
            rows = (await session.execute(stmt)).all()
        return [
            PendingAction(
                action_id=action.id,
                ticket_id=ticket_id,
                run_id=action.run_id,
                tool=action.tool,
                status=ActionStatus(action.status),
                params=action.params,
                edited_params=edited_params,
                dry_run_result=action.dry_run_result,
                risk_score=action.risk_score,
                risk_breakdown=action.risk_breakdown,
                created_at=action.created_at,
            )
            for action, ticket_id, edited_params in rows
        ]

    async def approve(
        self,
        action_id: uuid.UUID,
        *,
        scope: Scope,
        reviewer: str,
        amount_paise: int | None,
        note: str | None,
    ) -> ActionOutcome:
        edited = None if amount_paise is None else {"amount_paise": amount_paise}
        decision = ApprovalDecision.APPROVED if edited is None else ApprovalDecision.EDITED
        async with self._sessionmaker() as session:
            action, run = await _lock(session, action_id, scope)
            if amount_paise is not None and action.tool != REFUND_TOOL:
                raise InvalidEditError("Only a refund can be approved with a lower amount")
            if amount_paise is not None and amount_paise >= action.params["amount_paise"]:
                raise InvalidEditError("amount_paise must be lower than the proposed amount")
            if action.status == ActionStatus.PENDING_APPROVAL:
                if action.risk_score is None or action.risk_score > BLOCK_ABOVE:
                    raise DecisionConflictError("Action is above the risk limit")
                _decide(session, action, decision, reviewer, note, edited)
                action.status = ActionStatus.APPROVED.value
                await session.commit()
                _log("action_decided", action, run.ticket_id, decision=decision.value)
            else:
                await _require_same_approval(session, action, decision, edited)
            key, execute = action.idempotency_key, action.status == ActionStatus.APPROVED

        result = None
        if execute:
            result = await self._call("execute_approved_action", {"idempotency_key": key})
        outcome = await self._settle(action_id, scope)
        if outcome.status == ActionStatus.APPROVED:
            raise _unfinished(result)
        if outcome.status != ActionStatus.EXECUTED:
            raise DecisionConflictError(
                f"Nothing was done, the action is {outcome.status.value}"
                + (f": {outcome.error}" if outcome.error else "")
            )
        return outcome

    async def reject(
        self, action_id: uuid.UUID, *, scope: Scope, reviewer: str, note: str | None
    ) -> ActionOutcome:
        async with self._sessionmaker() as session:
            action, run = await _lock(session, action_id, scope)
            if action.status != ActionStatus.PENDING_APPROVAL:
                raise DecisionConflictError(f"Action is already {action.status}")
            _decide(session, action, ApprovalDecision.REJECTED, reviewer, note, None)
            action.status = ActionStatus.REJECTED.value
            outcome = await _apply_ending(session, action, run)
            await session.commit()
            _log("action_decided", action, run.ticket_id, decision="rejected")
            return outcome

    async def undo(self, action_id: uuid.UUID, *, scope: Scope, reviewer: str) -> ActionOutcome:
        async with self._sessionmaker() as session:
            action, _ = await _lock(session, action_id, scope)
            if action.status not in (ActionStatus.EXECUTED, ActionStatus.UNDONE):
                raise DecisionConflictError(f"Action is {action.status}, not executed")
            key, execute = action.idempotency_key, action.status == ActionStatus.EXECUTED

        result = None
        if execute:
            args = {"idempotency_key": key, "requested_by": reviewer}
            result = await self._call("undo_action", args)
        outcome = await self._settle(action_id, scope, only=ActionStatus.UNDONE)
        if outcome.status != ActionStatus.UNDONE:
            refusal = _refusal(result)
            raise DecisionConflictError(refusal) if refusal else _unfinished(result)
        return outcome

    async def _call(self, tool: str, args: dict[str, Any]) -> ToolResult | None:
        """The tool's answer, or None when it stayed unreachable. Safe to retry: same key.

        Failures are logged by type only: an error text can carry database values.
        """
        settings = self._settings
        for attempt in range(settings.agent_max_retries + 1):
            try:
                async with (
                    asyncio.timeout(settings.mcp_tool_timeout_seconds),
                    self._tools_factory() as tools,
                ):
                    result = await tools.call(tool, args)
                if not result.ok:
                    _log_failure(tool, "tool_error")
                return result
            except McpConfigError as exc:
                _log_failure(tool, type(exc).__name__)
                return ToolResult(ok=False, error="misconfigured")
            except Exception as exc:
                # Unreachable, timed out, or an error while closing the session, possibly after
                # the tool committed. A retry replays the stored outcome, and the caller must
                # still get to _settle.
                _log_failure(tool, type(exc).__name__)
                if attempt < settings.agent_max_retries:
                    await asyncio.sleep(settings.agent_retry_backoff_seconds * 2**attempt)
        return None

    async def _settle(
        self,
        action_id: uuid.UUID,
        scope: Scope,
        *,
        only: ActionStatus | None = None,
    ) -> ActionOutcome:
        """Read what really happened to the action and bring its run and ticket in line.

        only: leave them alone unless the action now has this status. An undo that did not
        happen must not touch the ticket of an action that ran automatically.
        """
        async with self._sessionmaker() as session:
            action, run = await _lock(session, action_id, scope)
            if only is not None and action.status != only:
                return _outcome(action, run)
            outcome = await _apply_ending(session, action, run)
            await session.commit()
            _log("action_settled", action, run.ticket_id, status=action.status)
            return outcome


async def _lock(
    session: AsyncSession, action_id: uuid.UUID, scope: Scope
) -> tuple[Action, AgentRun]:
    """The action, locked, and its run. Decisions on one action happen one at a time.

    An action outside the caller's scope is not found, like one that does not exist.
    """
    action = await session.scalar(
        select(Action)
        .join(AgentRun, Action.run_id == AgentRun.id)
        .join(Ticket, AgentRun.ticket_id == Ticket.id)
        .join(Customer, Ticket.customer_id == Customer.id)
        .where(Action.id == action_id, Action.tool.in_(ACTION_TOOLS), in_scope(scope))
        .with_for_update(of=Action)
    )
    if action is None:
        raise ActionNotFoundError
    run = await session.get_one(AgentRun, action.run_id)
    stale = run.created_at < datetime.now(UTC) - STALE_RUN_AFTER
    if run.graph_state.get("outcome") is None and not stale:
        # The runner still has to save the run and would overwrite the ticket's status.
        raise DecisionConflictError("The agent run has not finished yet")
    return action, run


def _decide(
    session: AsyncSession,
    action: Action,
    decision: ApprovalDecision,
    reviewer: str,
    note: str | None,
    edited_params: dict[str, Any] | None,
) -> None:
    session.add(
        Approval(
            action_id=action.id,
            reviewer=reviewer,
            decision=decision.value,
            edited_params=edited_params,
            note=note,
            decided_at=datetime.now(UTC),
        )
    )


async def _require_same_approval(
    session: AsyncSession,
    action: Action,
    decision: ApprovalDecision,
    edited_params: dict[str, Any] | None,
) -> None:
    """A repeated approval is fine if it says the same; anything else is a conflict."""
    approval = await session.scalar(select(Approval).where(Approval.action_id == action.id))
    if approval is None or approval.decision == ApprovalDecision.REJECTED:
        raise DecisionConflictError(f"Action is {action.status} and cannot be approved")
    if (approval.decision, approval.edited_params) != (decision, edited_params):
        raise DecisionConflictError("Action was already approved with a different amount")


def _settled_reasons(status: ActionStatus) -> set[str]:
    """The run reasons that say this status was already carried over to the run and ticket."""
    reasons = {_ENDINGS[status][1]}
    if status == ActionStatus.FAILED:
        reasons.update(HANDOVER_REASONS.values())
    if status == ActionStatus.UNDONE:
        reasons.add(RESHIP_UNDONE)
    return reasons


async def _apply_ending(session: AsyncSession, action: Action, run: AgentRun) -> ActionOutcome:
    """Set the run's outcome and reply and the ticket's status, once per action status."""
    status = ActionStatus(action.status)
    undo = action.undo_payload or {}
    ending = _ENDINGS.get(status)
    if ending is not None and run.graph_state.get("reason") not in _settled_reasons(status):
        reason = ending[1]
        if status == ActionStatus.FAILED:
            reason = handover_reason_for(action.error) or reason
        if status == ActionStatus.UNDONE and action.tool == RESHIP_TOOL:
            reason = RESHIP_UNDONE
        reply = NEEDS_HUMAN_REPLY
        if status == ActionStatus.EXECUTED and action.tool == RESHIP_TOOL:
            reply = reship_reply()
        elif status == ActionStatus.EXECUTED:
            amount = undo["amount_paise"]
            payment = await session.get_one(Payment, uuid.UUID(undo["payment_id"]))
            refunded = undo["previous_refunded_amount_paise"] + amount
            reply = refund_reply(amount, fully_refunded=refunded == payment.amount_paise)
        run.graph_state = {
            **run.graph_state,
            "outcome": ending[0],
            "reason": reason,
            "draft_reply": reply,
        }
        ticket = await session.get_one(Ticket, run.ticket_id, with_for_update=True)
        resolved = status == ActionStatus.EXECUTED
        ticket.status = (TicketStatus.RESOLVED if resolved else TicketStatus.ESCALATED).value
        ticket.resolved_at = datetime.now(UTC) if resolved else None
    return _outcome(action, run)


def _outcome(action: Action, run: AgentRun) -> ActionOutcome:
    return ActionOutcome(
        action_id=action.id,
        ticket_id=run.ticket_id,
        status=ActionStatus(action.status),
        amount_paise=(action.undo_payload or action.params)["amount_paise"],
        risk_score=action.risk_score,
        executed_at=action.executed_at,
        undone_at=action.undone_at,
        error=action.error,
        customer_reply=run.graph_state.get("draft_reply") or NEEDS_HUMAN_REPLY,
    )


def _unfinished(result: ToolResult | None) -> Exception:
    """Nothing happened: unreachable (no result) is worth a retry, a tool error is not."""
    return ExecutionUnavailableError() if result is None else ExecutionFailedError()


def _refusal(result: ToolResult | None) -> str:
    """Why the tool refused, when it answered with a refusal (ok=False in its data)."""
    data = result.data if result is not None and result.ok else None
    error = data.get("error") if isinstance(data, dict) else None
    return str(error) if error else ""


def _log_failure(tool: str, error: str) -> None:
    logger.error(json.dumps({"event": "admin_tool_failed", "tool": tool, "error": error}))


def _log(event: str, action: Action, ticket_id: uuid.UUID, **fields: str) -> None:
    """Ids and statuses only: never the reviewer, the note or amounts."""
    ids = {"action_id": action.id, "ticket_id": ticket_id, "run_id": action.run_id}
    logger.info(json.dumps({"event": event, **{k: str(v) for k, v in ids.items()}, **fields}))
