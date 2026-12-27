"""Limits of the public demo: how many tickets, agent runs and visitors there may be.

Checking and reserving is one step: every reservation takes the same lock and keeps it until the
caller commits, so what was counted cannot change before the new row is saved. The caller saves
the ticket or the demo in the same transaction, so a refusal leaves nothing behind.

demo_usage is counted, never the tickets or sessions: cleanup deletes those. The lock comes after
the customer's (app/demo/access.py), so that nobody holds it while waiting for a cleanup.
"""

import math
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from sqlalchemy import ColumnElement, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute

from app.core.config import Settings
from app.models.demo import DemoSession, DemoUsage
from app.models.enums import DemoUsageKind

LimitReason = Literal["visitor_limit", "ip_limit", "run_in_progress", "demo_busy", "daily_limit"]

HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
# Nobody knows when a run ends; most take less than a minute.
RUN_RETRY_AFTER = timedelta(seconds=15)

MESSAGES: dict[LimitReason, str] = {
    "visitor_limit": "You have reached the limit for one visitor. Please try again later.",
    "ip_limit": "There were many requests from your network. Please try again later.",
    "run_in_progress": "Your last ticket is still being worked on. Please wait until it is done.",
    "demo_busy": "The demo is busy right now. Please try again in a little while.",
    "daily_limit": "The demo has reached its limit for today. Please come back tomorrow.",
}
# For ip_limit when the wait is short: somebody else on the same network has a run going.
NETWORK_RUN_MESSAGE = (
    "Another ticket from your network is still being worked on. Please try again in a moment."
)


class LimitExceededError(Exception):
    """Answered with 429 (app/main.py). retry_after is in seconds."""

    def __init__(self, reason: LimitReason, wait: timedelta, message: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.message = message or MESSAGES[reason]
        self.retry_after = max(1, math.ceil(wait.total_seconds()))


async def _lock(session: AsyncSession) -> datetime:
    """One reservation at a time, until the commit. Returns the time, read after waiting."""
    await session.execute(
        select(func.pg_advisory_xact_lock(func.hashtextextended("demo_limits", 0)))
    )
    return datetime.now(UTC)


async def _full_until(
    session: AsyncSession,
    leaves: InstrumentedAttribute[Any],
    limit: int,
    *where: ColumnElement[bool],
) -> datetime | None:
    """None when fewer than limit rows match, else the value of `leaves` of the row whose going
    makes room: the limit-th from the top."""
    found: datetime | None = await session.scalar(
        select(leaves).where(*where).order_by(leaves.desc()).offset(limit - 1).limit(1)
    )
    return found


def _refuse(waits: list[LimitExceededError]) -> None:
    """Report the longest wait: after a shorter one the request would only be refused again."""
    if waits:
        raise max(waits, key=lambda wait: wait.retry_after)


async def _window_waits(
    session: AsyncSession,
    now: datetime,
    kind: DemoUsageKind,
    windows: list[tuple[LimitReason, int, timedelta, list[ColumnElement[bool]]]],
) -> list[LimitExceededError]:
    waits = []
    for reason, limit, window, whose in windows:
        inside = (DemoUsage.kind == kind.value, DemoUsage.created_at > now - window)
        oldest = await _full_until(session, DemoUsage.created_at, limit, *inside, *whose)
        if oldest is not None:
            waits.append(LimitExceededError(reason, oldest + window - now))
    return waits


async def reserve_start(
    session: AsyncSession, settings: Settings, *, visitor_id: uuid.UUID, ip: str
) -> None:
    """Count one demo start, or raise LimitExceededError. Ends the visitor's earlier sessions.

    The caller commits, together with the new session.
    """
    now = await _lock(session)
    mine = [DemoUsage.ip == ip]
    waits = await _window_waits(
        session,
        now,
        DemoUsageKind.START,
        [
            ("ip_limit", settings.demo_starts_per_ip_hour, HOUR, mine),
            ("ip_limit", settings.demo_starts_per_ip_day, DAY, mine),
        ],
    )
    # Expired, not deleted: cleanup removes the data in its own time. Before the count, so a
    # restart takes the place of the session it replaces.
    await session.execute(
        update(DemoSession)
        .where(DemoSession.visitor_id == visitor_id, DemoSession.expires_at > now)
        .values(expires_at=now)
    )
    live = DemoSession.expires_at > now
    ends = await _full_until(session, DemoSession.expires_at, settings.demo_active_visitors, live)
    if ends is not None:
        waits.append(LimitExceededError("demo_busy", ends - now))
    _refuse(waits)
    session.add(
        DemoUsage(kind=DemoUsageKind.START.value, visitor_id=visitor_id, ip=ip, created_at=now)
    )


async def reserve_ticket(
    session: AsyncSession,
    settings: Settings,
    *,
    session_id: uuid.UUID,
    ip: str,
    ticket_id: uuid.UUID,
) -> None:
    """Count one ticket and take a slot for its agent run, or raise LimitExceededError.

    The caller commits, together with the ticket. The slot is held until release_slot, or until
    nobody has renewed it for demo_run_slot_seconds.
    """
    now = await _lock(session)
    visitor_id = await visitor_of(session, session_id)
    visitor, address = [DemoUsage.visitor_id == visitor_id], [DemoUsage.ip == ip]
    waits = await _window_waits(
        session,
        now,
        DemoUsageKind.TICKET,
        [
            ("visitor_limit", settings.demo_tickets_per_visitor_hour, HOUR, visitor),
            ("ip_limit", settings.demo_tickets_per_ip_hour, HOUR, address),
            ("ip_limit", settings.demo_tickets_per_ip_day, DAY, address),
            ("daily_limit", settings.demo_tickets_per_day, DAY, []),
        ],
    )
    running = DemoUsage.slot_expires_at > now  # not for a finished run: its slot is empty
    slots: list[tuple[LimitReason, int, list[ColumnElement[bool]], str]] = [
        ("run_in_progress", settings.demo_runs_per_visitor, visitor, ""),
        ("ip_limit", settings.demo_runs_per_ip, address, NETWORK_RUN_MESSAGE),
        ("demo_busy", settings.demo_runs_total, [], ""),
    ]
    for reason, limit, whose, message in slots:
        if await _full_until(session, DemoUsage.slot_expires_at, limit, running, *whose):
            waits.append(LimitExceededError(reason, RUN_RETRY_AFTER, message))
    _refuse(waits)
    session.add(
        DemoUsage(
            kind=DemoUsageKind.TICKET.value,
            visitor_id=visitor_id,
            ip=ip,
            ticket_id=ticket_id,
            created_at=now,
            slot_expires_at=now + timedelta(seconds=settings.demo_run_slot_seconds),
        )
    )


async def visitor_of(session: AsyncSession, session_id: uuid.UUID) -> uuid.UUID:
    """Who is behind a session: the same id after every restart of the demo."""
    return (
        await session.scalars(select(DemoSession.visitor_id).where(DemoSession.id == session_id))
    ).one()


async def renew_slot(session: AsyncSession, settings: Settings, ticket_id: uuid.UUID) -> None:
    """Keep the slot of a run that is still going. A released slot stays released."""
    until = datetime.now(UTC) + timedelta(seconds=settings.demo_run_slot_seconds)
    await session.execute(
        update(DemoUsage)
        .where(DemoUsage.ticket_id == ticket_id, DemoUsage.slot_expires_at.is_not(None))
        .values(slot_expires_at=until)
    )


async def release_slot(session: AsyncSession, ticket_id: uuid.UUID) -> None:
    await session.execute(
        update(DemoUsage).where(DemoUsage.ticket_id == ticket_id).values(slot_expires_at=None)
    )
