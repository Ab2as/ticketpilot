"""Delete expired demo visitors and all their data, and usage that no limit counts any more.

The API does it every hour by itself (app/main.py); python -m app.demo.cleanup does it now. Several
copies may run at once: a visitor that another copy is deleting is skipped.

Each visitor goes in one transaction, so completely or not at all. Rows are found only through
customers.demo_session_id, so nobody else's data can be reached. Every foreign key is RESTRICT: a
row that was missed makes the delete fail instead of leaving data behind.

Exits with 1 when a visitor could not be deleted. Running it again is safe.
"""

import asyncio
import json
import logging
import sys
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.agents.approvals import STALE_RUN_AFTER
from app.core.config import get_settings
from app.core.locks import lock_customer
from app.demo.limits import DAY
from app.models.business import Customer, Order, Payment, Shipment
from app.models.demo import DemoSession, DemoUsage
from app.models.support import Action, AgentRun, Approval, Ticket

logger = logging.getLogger("ticketpilot.demo")


@dataclass(frozen=True)
class CleanupResult:
    deleted: int
    # Still has an unfinished agent run, or another cleanup is on it: left for the next time.
    skipped: int
    failed: int


async def delete_expired_visitors(
    sessionmaker: async_sessionmaker[AsyncSession], *, now: datetime
) -> CleanupResult:
    async with sessionmaker() as session:
        expired = (
            await session.scalars(
                select(DemoSession.id)
                .where(DemoSession.expires_at <= now)
                .order_by(DemoSession.expires_at)
            )
        ).all()
    deleted = failed = 0
    for session_id in expired:
        try:
            async with sessionmaker() as session:
                if await delete_visitor(session, session_id, now=now):
                    await session.commit()
                    deleted += 1
        except Exception as exc:
            # The type only: a database error's text carries row values.
            failed += 1
            _log(logging.ERROR, "demo_cleanup_failed", session_id, error=type(exc).__name__)
    return CleanupResult(deleted, len(expired) - deleted - failed, failed)


async def clean_up(sessionmaker: async_sessionmaker[AsyncSession]) -> CleanupResult:
    now = datetime.now(UTC)
    result = await delete_expired_visitors(sessionmaker, now=now)
    async with sessionmaker() as session:
        # A slot that is still open is closed by the recovery (app/demo/recovery.py).
        await session.execute(
            delete(DemoUsage).where(
                DemoUsage.created_at <= now - DAY, DemoUsage.slot_expires_at.is_(None)
            )
        )
        await session.commit()
    _log(
        logging.INFO,
        "demo_cleanup_finished",
        deleted=result.deleted,
        skipped=result.skipped,
        failed=result.failed,
    )
    return result


async def delete_visitor(session: AsyncSession, session_id: uuid.UUID, *, now: datetime) -> bool:
    """Delete one expired visitor without committing. False: not now, and nothing was deleted."""
    locked = await session.scalar(
        select(DemoSession.id)
        .where(DemoSession.id == session_id, DemoSession.expires_at <= now)
        .with_for_update(skip_locked=True)
    )
    if locked is None:
        return False
    mine = Customer.demo_session_id == session_id
    for customer_id in (await session.scalars(select(Customer.id).where(mine))).all():
        await lock_customer(session, customer_id)  # waits for a refund, reship or undo
    # Waits for a ticket that is being created, and makes later ones wait (lock_own_customer).
    await session.execute(select(Customer.id).where(mine).with_for_update())

    customers = select(Customer.id).where(mine)
    orders = select(Order.id).where(Order.customer_id.in_(customers))
    tickets = select(Ticket.id).where(Ticket.customer_id.in_(customers))
    runs = select(AgentRun.id).where(AgentRun.ticket_id.in_(tickets))
    actions = select(Action.id).where(Action.run_id.in_(runs))
    running = await session.scalar(
        select(AgentRun.id)
        .where(
            AgentRun.ticket_id.in_(tickets),
            AgentRun.graph_state["outcome"].astext.is_(None),
            AgentRun.created_at > now - STALE_RUN_AFTER,
        )
        .limit(1)
    )
    if running is not None:
        return False
    # Children before parents.
    for statement in (
        delete(Approval).where(Approval.action_id.in_(actions)),
        delete(Action).where(Action.run_id.in_(runs)),
        delete(AgentRun).where(AgentRun.ticket_id.in_(tickets)),
        delete(Ticket).where(Ticket.customer_id.in_(customers)),
        delete(Shipment).where(Shipment.order_id.in_(orders)),
        delete(Payment).where(Payment.order_id.in_(orders)),
        delete(Order).where(Order.customer_id.in_(customers)),
        delete(Customer).where(mine),
        delete(DemoSession).where(DemoSession.id == session_id),
    ):
        await session.execute(statement.execution_options(synchronize_session=False))
    return True


def _log(level: int, event: str, session_id: uuid.UUID | None = None, **fields: Any) -> None:
    ids = {} if session_id is None else {"demo_session_id": str(session_id)}
    logger.log(level, json.dumps({"event": event, **ids, **fields}))


async def run(database_url: str) -> int:
    """Clean up once and return the exit code."""
    engine = create_async_engine(database_url)
    try:
        result = await clean_up(async_sessionmaker(engine, expire_on_commit=False))
    finally:
        await engine.dispose()
    return 1 if result.failed else 0


def main() -> int:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(message)s")
    return asyncio.run(run(settings.database_url))


if __name__ == "__main__":
    sys.exit(main())
