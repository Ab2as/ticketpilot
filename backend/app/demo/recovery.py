"""Runs that were cut off, for example by a restart of the API: tell the visitor and stop waiting.

A run that is going renews its slot (app/demo/limits.py). An expired slot therefore means that
nobody works on the ticket any more. The run is marked failed and a person takes the ticket. It is
NEVER run again: a refund or reship may already have happened, and actions stay as they are.

Any number of copies may do this at once: each run is locked, and skipped by the others.
"""

import json
import logging
import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.replies import NEEDS_HUMAN_REPLY
from app.models.demo import DemoUsage
from app.models.enums import TicketStatus
from app.models.support import AgentRun, Ticket

logger = logging.getLogger("ticketpilot.demo")

INTERRUPTED = {
    "outcome": "failed",
    "reason": "run_interrupted",
    "draft_reply": NEEDS_HUMAN_REPLY,
}


async def fail_interrupted_runs(sessionmaker: async_sessionmaker[AsyncSession]) -> int:
    """Close every expired slot. Returns how many runs were marked failed."""
    async with sessionmaker() as session:
        expired = (
            await session.scalars(
                select(DemoUsage.id).where(DemoUsage.slot_expires_at <= datetime.now(UTC))
            )
        ).all()
    failed = 0
    for usage_id in expired:
        try:
            async with sessionmaker() as session:
                failed += await _close(session, usage_id)
                await session.commit()
        except Exception as exc:
            # The type only: a database error's text carries row values.
            _log(logging.ERROR, "run_recovery_failed", usage_id=usage_id, error=type(exc).__name__)
    return failed


async def _close(session: AsyncSession, usage_id: uuid.UUID) -> bool:
    """Whether the run was marked failed: not when it has an outcome or its ticket is gone."""
    # Lock order as in AgentRunner._save: the slot, the run, the ticket.
    usage = await session.scalar(
        select(DemoUsage)
        .where(DemoUsage.id == usage_id, DemoUsage.slot_expires_at <= datetime.now(UTC))
        .with_for_update(skip_locked=True)
    )
    if usage is None or usage.ticket_id is None:
        return False
    usage.slot_expires_at = None
    run = await session.scalar(
        select(AgentRun)
        .where(AgentRun.ticket_id == usage.ticket_id)
        .order_by(AgentRun.created_at.desc())
        .limit(1)
        .with_for_update()
    )
    if run is not None and run.graph_state.get("outcome") is not None:
        return False
    ticket = await session.get(Ticket, usage.ticket_id, with_for_update=True)
    if ticket is None:
        return False
    if run is None:  # stopped before the agent started
        run = AgentRun(
            ticket_id=ticket.id,
            steps=[],
            tokens_in=0,
            tokens_out=0,
            cost_micro_usd=0,
            latency_ms=0,
        )
        session.add(run)
    run.graph_state = dict(INTERRUPTED)
    ticket.status = TicketStatus.ESCALATED.value
    await session.flush()
    _log(logging.WARNING, "agent_run_interrupted", ticket_id=ticket.id, run_id=run.id)
    return True


def _log(level: int, event: str, *, error: str | None = None, **ids: uuid.UUID) -> None:
    fields = {key: str(value) for key, value in ids.items()}
    logger.log(level, json.dumps({"event": event, **fields, **({"error": error} if error else {})}))
